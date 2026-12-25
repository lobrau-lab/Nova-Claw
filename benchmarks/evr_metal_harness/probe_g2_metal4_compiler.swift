import Foundation
import Metal

// Standalone compiler/toolchain capability probe (NOT tensor execution proof).
// Build only in G3 with: xcrun swiftc -O probe_g2_metal4_compiler.swift -o /tmp/probe_g2_metal4_compiler
// Do not compile/run now.

struct ProbeResult: Codable {
    let probe: String
    let label: String
    let has_mtl_device: Bool
    let supports_apple10: Bool?
    let residency_set_created: Bool?
    let residency_set_committed: Bool?
    let mtl4_compiler_created: Bool?
    let mtl4_noop_compiled: Bool?
    let errors: [String]
}

func probe() -> ProbeResult {
    var errors: [String] = []
    guard let device = MTLCreateSystemDefaultDevice() else {
        return ProbeResult(probe: "g2_metal4_compiler", label: "compiler/toolchain probe (NOT tensor execution proof)", has_mtl_device: false, supports_apple10: nil, residency_set_created: nil, residency_set_committed: nil, mtl4_compiler_created: nil, mtl4_noop_compiled: nil, errors: ["no_mtl_device"])
    }

    let supportsApple10 = device.supportsFamily(.apple10)
    var residencyCreated: Bool? = nil
    var residencyCommitted: Bool? = nil
    var mtl4CompilerCreated: Bool? = nil
    var mtl4NoopCompiled: Bool? = nil

    if #available(macOS 15.0, *) {
        do {
            let desc = MTLResidencySetDescriptor()
            desc.initialCapacity = 1
            let rs = try device.makeResidencySet(descriptor: desc)
            residencyCreated = true
            rs.commit()
            residencyCommitted = true
        } catch {
            residencyCreated = residencyCreated ?? false
            residencyCommitted = false
            errors.append("residency_set: \(error)")
        }
    } else {
        errors.append("residency_set_unavailable: requires macOS 15.0+")
    }

    if #available(macOS 26.0, *) {
        // MTL4 APIs are SDK-version dependent; probe dynamically to keep source buildable across minor API shifts.
        do {
            let descClass: AnyClass? = NSClassFromString("MTL4CompilerDescriptor")
            if descClass == nil {
                errors.append("mtl4_unavailable: MTL4CompilerDescriptor class missing")
            } else {
                let desc = MTL4CompilerDescriptor()
                let compiler = try device.makeCompiler(descriptor: desc)
                mtl4CompilerCreated = true
                let opts = MTLCompileOptions()
                opts.languageVersion = .version4_0
                let src = """
                #include <metal_stdlib>
                using namespace metal;
                kernel void noop_probe(device uint *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
                    if (gid == 0) { out[0] = 1; }
                }
                """
                let libDesc = MTL4LibraryDescriptor()
                libDesc.source = src
                libDesc.options = opts
                let lib = try compiler.makeLibrary(descriptor: libDesc)
                mtl4NoopCompiled = !lib.functionNames.isEmpty
            }
        } catch {
            if mtl4CompilerCreated == nil { mtl4CompilerCreated = false }
            mtl4NoopCompiled = false
            errors.append("mtl4_compile: \(error)")
        }
    } else {
        errors.append("mtl4_unavailable: requires macOS 26.0+")
    }

    return ProbeResult(
        probe: "g2_metal4_compiler",
        label: "compiler/toolchain probe (NOT tensor execution proof)",
        has_mtl_device: true,
        supports_apple10: supportsApple10,
        residency_set_created: residencyCreated,
        residency_set_committed: residencyCommitted,
        mtl4_compiler_created: mtl4CompilerCreated,
        mtl4_noop_compiled: mtl4NoopCompiled,
        errors: errors
    )
}

let result = probe()
let enc = JSONEncoder()
enc.outputFormatting = [.prettyPrinted, .sortedKeys]
if let data = try? enc.encode(result), let s = String(data: data, encoding: .utf8) {
    print(s)
} else {
    print("{\"probe\":\"g2_metal4_compiler\",\"error\":\"encode_failed\"}")
}
