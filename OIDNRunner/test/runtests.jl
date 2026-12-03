using Test, OIDNRunner, Mantle
using .OIDNRunner.DNNKernels

const exports = joinpath(@__DIR__, "references")
@testset "OIDN transforms" begin
    for x in Float32[0, 1.0f-7, 0.001, 0.1, 1, 100, 65504]
        @test isapprox(OIDNRunner.pu_inverse(OIDNRunner.pu_forward(x)), x; rtol = 1.0f-5, atol = 1.0f-8)
    end
    @test OIDNRunner.inputscale(ones(Float32, 4, 4, 3)) ≈ 0.18f0 rtol = 1.0f-5
    @test OIDNRunner.inputscale(zeros(Float32, 4, 4, 3)) == 1.0f0
end

@testset "native OIDN matches upstream" begin
    d = OIDNDenoiser(; precision = Float32, tilesize = 768)
    try
        for (kind, name) in OIDNRunner.MODEL_NAMES
            refs = DNNKernels.readsafetensors(joinpath(exports, name * "-reference.safetensors"))
            out = OIDNRunner.network(d, kind, refs["input"][:, :, :, 1])
            @test maximum(abs.(out .- refs["output"][:, :, :, 1])) < 5.0f-6
        end
        for file in ("pipeline-reference.safetensors", "tiled-reference.safetensors")
            ref = DNNKernels.readsafetensors(joinpath(exports, file))
            color = ref["color"][:, :, :, 1];alb = ref["albedo"][:, :, :, 1];normal = ref["normal"][:, :, :, 1]
            original = copy(color)
            guides = OIDNRunner.prefilter(d, alb, normal)
            @test maximum(abs.(guides.albedo .- ref["filtered_albedo"][:, :, :, 1])) < 5.0f-6
            @test maximum(abs.(guides.normal .- ref["filtered_normal"][:, :, :, 1])) < 5.0f-6
            out = denoise(d, color; albedo = alb, normal)
            expected = ref["output"][:, :, :, 1]
            rms = sqrt(sum(abs2, out .- expected) / sum(abs2, expected))
            @test rms < 1.0f-5
            @test all(isfinite, out)
            @test color == original
            @test maximum(out) > 1
        end
    finally
        OIDNRunner.release!(d)
    end
    @test isempty(d.models)
end

@testset "RGB matrices and planar arrays denoise identically" begin
    ref = DNNKernels.readsafetensors(joinpath(exports, "pipeline-reference.safetensors"))
    color = ref["color"][:, :, :, 1]; albedo = ref["albedo"][:, :, :, 1]; normal = ref["normal"][:, :, :, 1]
    rgb(a) = [OIDNRunner.RGB{Float32}(a[x, y, 1], a[x, y, 2], a[x, y, 3]) for x in axes(a, 1), y in axes(a, 2)]
    d = OIDNDenoiser(; precision = Float32)
    try
        @test denoise(d, rgb(color); albedo = rgb(albedo), normal = rgb(normal)) == denoise(d, color; albedo, normal)
    finally
        OIDNRunner.release!(d)
    end
end

caps = DNNKernels.caps(OIDNRunner.preferredbackend())
if caps.coopmat && caps.tile in (8, 16)
    include("test_coopmat.jl")
else
    @testset "OIDN without cooperative matrices" begin
        d = OIDNDenoiser()
        @test d.precision === Float32
        @test_throws "OIDN needs 8x8 or 16x16 cooperative matrices" OIDNRunner.convmatrixtile(d.backend)
    end
end

@testset "Float32 device graph refreshes exposure on replay" begin
    ref = DNNKernels.readsafetensors(joinpath(exports, "pipeline-reference.safetensors"))
    rgb = OIDNRunner.RGB{Float32}
    function pixels(v, make)
        return [make(v[x, y, 1, 1], v[x, y, 2, 1], v[x, y, 3, 1])
                for x in axes(v, 1), y in axes(v, 2)]
    end
    channels(image) = [getfield(p, k) for p in Array(image), k in (:r, :g, :b)]
    color = pixels(ref["color"], rgb)
    albedo = pixels(ref["albedo"], rgb)
    normal = pixels(ref["normal"], tuple)
    expected = dropdims(ref["output"]; dims = 4)
    d = OIDNDenoiser(; precision = Float32, tilesize = 256)
    buffers = Mantle.Buffer[]
    try
        dev = Mantle.todevice(d.backend)
        for image in (fill(zero(rgb), size(color)), color, albedo, normal)
            push!(buffers, Mantle.Buffer(dev, image))
        end
        out, c, a, n = Mantle.storage.(buffers)
        function check(reference)
            OIDNRunner.denoise!(d, out, c, a, n)
            got = channels(out)
            @test sqrt(sum(abs2, got .- reference) / sum(abs2, reference)) < 2f-4
        end
        OIDNRunner.prepare_denoise!(d, out, c, a, n)
        @test Array(out) == fill(zero(rgb), size(color))
        plan = d.workspace[:denoise_graph].plan
        check(expected)
        @test d.workspace[:denoise_graph].plan === plan
        copyto!(c, map(p -> rgb(2p.r, 2p.g, 2p.b), color))
        check(2 .* expected)
        @test d.workspace[:denoise_graph].plan === plan

        # The second tile reads pixels from the first tile's output region.
        extend(img) = [img[mod1(x, size(img, 1)), mod1(y, size(img, 2))] for x in 1:272, y in 1:32]
        for image in (fill(zero(rgb), 272, 32), extend(color), extend(albedo), extend(normal))
            push!(buffers, Mantle.Buffer(dev, image))
        end
        out, c, a, n = Mantle.storage.(buffers[5:8])
        OIDNRunner.denoise!(d, out, c, a, n; clean_aux = true)
        OIDNRunner.denoise!(d, c, c, a, n; clean_aux = true)
        @test channels(c) ≈ channels(out)
    finally
        OIDNRunner.release!(d)
        foreach(Mantle.free!, buffers)
    end
end
