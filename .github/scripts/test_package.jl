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
for name in get(TEST_ARTIFACTS, package, String[])
    ensure_artifact_installed(name, joinpath(package, "Artifacts.toml"))
end

test_args = package == "DNNKernels" ? ["--skip-model-coverage"] : ["--software-gpu"]
Pkg.test(package; julia_args=`--threads=2`, test_args)
