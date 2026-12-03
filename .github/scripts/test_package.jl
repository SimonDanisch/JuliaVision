using Pkg
using Pkg.Artifacts: ensure_artifact_installed

# The model loaders install their runtime artifacts lazily. Install the optional
# reference fixtures used by these suites explicitly so a missing download fails CI.
const TEST_ARTIFACTS = Dict(
    "KokoroRunner" => ["kokoro-refs"],
    "MatAnyoneRunner" => ["matanyone-refs"],
    "QwenImageRunner" => ["qwenimage21-refs"],
    "SAM2Runner" => ["sam2-large-refs"],
)

package = only(ARGS)
Pkg.instantiate(; allow_autoprecomp=false)
using Lavapipe_jll

# Use the bundled driver before any package can initialize Vulkan.
ENV["VK_DRIVER_FILES"] = Lavapipe_jll.lvp_icd
println("Lavapipe_jll ", pkgversion(Lavapipe_jll), " ICD ", ENV["VK_DRIVER_FILES"])

for name in get(TEST_ARTIFACTS, package, String[])
    ensure_artifact_installed(name, joinpath(package, "Artifacts.toml"))
end

# Keep the monorepo's relative package sources anchored to its root project.
# Pkg.test's generated sandbox resolves a runner's sibling paths from the root.
empty!(ARGS)
push!(ARGS, package == "DNNKernels" ? "--skip-model-coverage" : "--software-gpu")
suite = abspath(package, "test", "runtests.jl")
cd(dirname(suite)) do
    include(suite)
end
