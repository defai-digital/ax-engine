//! Contiguous float32 matrix-vector multiplication using macOS Accelerate.

const ROW_MAJOR: i32 = 101;
const NO_TRANSPOSE: i32 = 111;

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        layout: i32,
        transpose: i32,
        rows: i32,
        columns: i32,
        alpha: f32,
        matrix: *const f32,
        leading_dimension: i32,
        input: *const f32,
        input_stride: i32,
        beta: f32,
        output: *mut f32,
        output_stride: i32,
    );
}

/// Set `output = matrix * input`, with `output.len()` row-major rows.
pub fn matvec(matrix: &[f32], input: &[f32], output: &mut [f32]) {
    assert!(!input.is_empty() && !output.is_empty());
    assert_eq!(input.len().checked_mul(output.len()), Some(matrix.len()));
    let rows = i32::try_from(output.len()).expect("CBLAS row count exceeds i32");
    let columns = i32::try_from(input.len()).expect("CBLAS column count exceeds i32");
    // SAFETY: Rust slices cover the checked dimensions with unit
    // strides. The mutable output cannot alias either immutable input.
    unsafe {
        cblas_sgemv(
            ROW_MAJOR,
            NO_TRANSPOSE,
            rows,
            columns,
            1.0,
            matrix.as_ptr(),
            columns,
            input.as_ptr(),
            1,
            0.0,
            output.as_mut_ptr(),
            1,
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rectangular_row_major_matvec() {
        let matrix = [1.0, 2.0, 3.0, -4.0, 5.0, 6.0];
        let mut output = [100.0, 100.0];
        super::matvec(&matrix, &[2.0, 0.0, 1.0], &mut output);
        assert_eq!(output, [5.0, -2.0]);
    }
}
