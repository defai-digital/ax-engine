import Testing
@testable import AXEngineApp

@Test func gpuNoticeStartsWithVersionNineOnEarlierAppleSilicon() {
    for chip in ["Apple M1", "Apple M2 Ultra", "Apple M3 Max", "Apple M4 Pro"] {
        #expect(!HostInfo.needsGPUNotice(version: "8.99.1", chip: chip))
        #expect(HostInfo.needsGPUNotice(version: "9.0.0", chip: chip))
        #expect(HostInfo.needsGPUNotice(version: "10.0.0", chip: chip))
    }
}

@Test func gpuNoticeSkipsNewerOrUnidentifiedHardwareAndDevelopmentBundles() {
    for chip in ["Apple M5", "Apple M5 Pro", "Apple M5 Max", "Apple M6", "Apple M10 Ultra",
                 "Mac", "Intel Core i9", "Apple M", "Apple M4x"] {
        #expect(!HostInfo.needsGPUNotice(version: "9.0.0", chip: chip))
    }
    #expect(!HostInfo.needsGPUNotice(version: nil, chip: "Apple M4"))
    #expect(!HostInfo.needsGPUNotice(version: "Development", chip: "Apple M4"))
}
