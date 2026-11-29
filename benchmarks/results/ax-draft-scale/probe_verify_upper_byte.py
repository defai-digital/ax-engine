#!/usr/bin/env python3
"""Time upper-byte FP16 projections against the AX MXFP4 verifier on real weights."""

import argparse
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from probe_pair_window import make_kernels, projections


def kernel(name, inputs, source):
    return mx.fast.metal_kernel(name=name, input_names=inputs, output_names=["out"], source=source)


pack = kernel(
    "ax_verify_upper_byte_pack",
    ["dense"],
    """
    uint i=thread_position_in_grid.x, l=i%32;
    // Group weights in the SIMD matrix fragment's lane order.
    uint tile=i/32/(KDim/16), base=i/32%(KDim/16)*16;
    uint row=((l>>1)&3u)|((l>>2)&4u), col=((l&1u)<<1)|((l>>1)&4u);
    uint result=0;
    for(uint j=0;j<2;j++) for(uint e=0;e<2;e++) {
        uint code=as_type<ushort>(dense[(tile*8+col+e)*KDim+base+8*j+row])>>8;
        result|=(code<<((2*j+e)*8));
    }
    out[i]=result;
""",
)
mma = kernel(
    "ax_verify_upper_byte_mma",
    ["x", "w"],
    """
    uint sg=simdgroup_index_in_threadgroup, l=thread_index_in_simdgroup;
    uint n0=(threadgroup_position_in_grid.x*Tiles+sg/Split)*8;
    uint row=((l>>1)&3u)|((l>>2)&4u), col=((l&1u)<<1)|((l>>1)&4u);
    simdgroup_matrix<float,8,8> acc=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for(uint base=(sg%Split)*16;base<KDim;base+=16*Split) {
        uint payload=w[(n0/8*(KDim/16)+base/16)*32+l];
        _Pragma("clang loop unroll(full)")
        for(uint j=0;j<2;j++){
            simdgroup_matrix<half,8,8> wt,xt;
            for(uint e=0;e<2;e++){
                wt.thread_elements()[e]=as_type<half>(ushort(((payload>>((2*j+e)*8))&255u)<<8));
                xt.thread_elements()[e]=row<Rows?x[row*KDim+base+8*j+col+e]:half(0);
            }
            simdgroup_multiply_accumulate(acc,xt,wt,acc);
        }
    }
    if constexpr (Split==1) {
        if(row<Rows) for(uint e=0;e<2;e++)out[row*NDim+n0+col+e]=half(acc.thread_elements()[e]);
    } else {
        threadgroup float partial[Split*Tiles*64];
        for(uint e=0;e<2;e++)partial[sg*64+row*8+col+e]=acc.thread_elements()[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg%Split==0 && row<Rows)for(uint e=0;e<2;e++){
            float sum=0;for(uint g=0;g<Split;g++)sum+=partial[(sg+g)*64+row*8+col+e];
            out[row*NDim+n0+col+e]=half(sum);
        }
    }
""",
)
dot = kernel(
    "ax_verify_upper_byte_scalar",
    ["x", "w"],
    """
    uint sg=simdgroup_index_in_threadgroup, l=thread_index_in_simdgroup;
    uint n0=(threadgroup_position_in_grid.x*Groups+sg)*Cols;
    float acc[Rows][Cols]={};
    for(uint base=l*8;base<KDim;base+=32*8){
        float4 xa[Rows],xb[Rows];
        for(uint m=0;m<Rows;m++){
            const device half4* a=reinterpret_cast<const device half4*>(x+m*KDim+base);
            xa[m]=float4(a[0]);
            xb[m]=float4(a[1]);
        }
        for(uint c=0;c<Cols;c++){
            const device uchar4* wt=reinterpret_cast<const device uchar4*>(w+(n0+c)*KDim+base);
            float4 wa=float4(as_type<half4>(ushort4(wt[0])<<8));
            float4 wb=float4(as_type<half4>(ushort4(wt[1])<<8));
            for(uint m=0;m<Rows;m++)acc[m][c]+=metal::dot(wa,xa[m])+metal::dot(wb,xb[m]);
        }
    }
    for(uint m=0;m<Rows;m++)for(uint c=0;c<Cols;c++){
        float v=simd_sum(acc[m][c]); if(l==0)out[m*NDim+n0+c]=half(v);
    }
""",
)


def measure(default, w, sc, dense, hi, tiled, m):
    n, k = dense.shape
    xs = [mx.random.normal((m, k)).astype(mx.float16) for _ in range(6)]
    mx.eval(xs)
    modes = (
        ["window", "dense"]
        + [f"dot-{g}-{c}" for g in (1, 2, 4) for c in (1, 2, 4)]
        + [f"mma-{t}-{s}" for t in (1, 2, 4) for s in (1, 2, 4, 8) if t * s <= 16]
    )

    def run(z, x):
        templates = [("KDim", k), ("NDim", n), ("Rows", m)]
        common = dict(output_shapes=[(m, n)], output_dtypes=[mx.float16])
        if z == "window":
            return default(
                inputs=[x, w, sc],
                template=templates + [("InputT", mx.float16)],
                grid=(n // 2 * 32, 1, 1),
                threadgroup=(64, 1, 1),
                **common,
            )[0]
        if z == "dense":
            return x @ dense.T
        op, a, b = z.split("-")
        a, b = int(a), int(b)
        if op == "dot":
            return dot(
                inputs=[x, hi],
                template=templates + [("Groups", a), ("Cols", b)],
                grid=(n // b * 32, 1, 1),
                threadgroup=(a * 32, 1, 1),
                **common,
            )[0]
        return mma(
            inputs=[x, tiled],
            template=templates + [("Tiles", a), ("Split", b)],
            grid=(n // 8 * b * 32, 1, 1),
            threadgroup=(a * b * 32, 1, 1),
            **common,
        )[0]

    times = {z: [] for z in modes}
    for i in range(22):
        for z in modes[i % len(modes) :] + modes[: i % len(modes)]:
            tic = time.perf_counter_ns()
            mx.eval(run(z, xs[i % 6]))
            if i >= 6:
                times[z].append((time.perf_counter_ns() - tic) / 1e6)
    reference = mx.stack([run("window", x) for x in xs])
    shape = {}
    for z in modes:
        output = mx.stack([run(z, x) for x in xs])
        err = mx.abs(output.astype(mx.float32) - reference.astype(mx.float32))
        shape[z] = dict(
            ms=statistics.median(times[z]),
            max_error=float(mx.max(err).item()),
            different_values=int(mx.sum(err != 0).item()),
            changed_rows=int(
                mx.sum(mx.argmax(output, axis=-1) != mx.argmax(reference, axis=-1)).item()
            ),
        )
    return shape


def run_all(pack_path, report, seed):
    mx.random.seed(seed)
    default = make_kernels(
        Path(__file__).resolve().parents[3] / "crates/ax-engine-mlx/src/model/shared/verify_qmm.rs"
    )[2, 2]
    results = {}
    for name, (w, sc) in projections(pack_path).items():
        n, k = w.shape
        k *= 8
        dense = mx.dequantize(w, sc, group_size=32, bits=4, mode="mxfp4", dtype=mx.float16)
        if k % 256 or n % 32:
            raise ValueError(f"Unsupported matrix geometry: {name} {(n, k)}")
        bits = dense.view(mx.uint16)
        lo = int(mx.sum((bits & 255) != 0).item())
        hi = (bits >> 8).astype(mx.uint8)
        mx.eval(hi)
        if lo:
            results[name] = {"low_byte_nonzero": lo, "weights": n * k}
            continue
        tiled = pack(
            inputs=[dense],
            template=[("KDim", k)],
            grid=(n * k // 4, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n * k // 4,)],
            output_dtypes=[mx.uint32],
        )[0]
        mx.eval(tiled)
        for m in (4, 8):
            shape = measure(default, w, sc, dense, hi, tiled, m)
            results[f"{name}-{m}"] = shape
            best = min(shape, key=lambda z: shape[z]["ms"])
            print(name, m, best, shape[best], shape["window"], flush=True)
    report.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args()
    run_all(args.pack, args.output, args.seed)
