module LiveGLTF

using Bonito, GeometryBasics, Hikari, JSON3, Mantle, PNGFiles
using FileIO: load

include("hikari_studio.jl")
include("hikari_gltf.jl")

const MAX_UPLOAD_BYTES = 32 << 20

function unpack_glb(bytes)
    20 <= length(bytes) <= MAX_UPLOAD_BYTES ||
        throw(ArgumentError("Choose a GLB file up to 32 MiB"))
    input = IOBuffer(bytes)
    ltoh(read(input, UInt32)) == 0x46546c67 && ltoh(read(input, UInt32)) == 2 ||
        throw(ArgumentError("Choose a glTF 2.0 binary (.glb) file"))
    ltoh(read(input, UInt32)) == length(bytes) ||
        throw(ArgumentError("The GLB file is incomplete"))
    size = Int(ltoh(read(input, UInt32)))
    0 < size <= length(bytes) - 20 && ltoh(read(input, UInt32)) == 0x4e4f534a ||
        throw(ArgumentError("The GLB scene metadata is missing"))
    metadata = JSON3.read(read(input, size))
    required = get(metadata, :extensionsRequired, ())
    for extension in ("KHR_draco_mesh_compression", "EXT_meshopt_compression", "KHR_texture_basisu")
        extension in required && throw(ArgumentError("Re-export without $extension compression"))
    end
    any(item -> haskey(item, :uri), get(metadata, :buffers, ())) &&
        throw(ArgumentError("Export the GLB with its buffers embedded"))
    all(item -> haskey(item, :bufferView) && !haskey(item, :uri), get(metadata, :images, ())) ||
        throw(ArgumentError("Export the GLB with its textures embedded"))
    length(bytes) - position(input) >= 8 || throw(ArgumentError("The GLB has no embedded geometry buffer"))
    bin_size = Int(ltoh(read(input, UInt32)))
    ltoh(read(input, UInt32)) == 0x004e4942 && bin_size <= length(bytes) - position(input) ||
        throw(ArgumentError("The GLB geometry buffer is incomplete"))
    return metadata, read(input, bin_size)
end

function upload_scene(bytes, size)
    metadata, buffer = unpack_glb(bytes)
    asset, transform = gltf_preview_asset(MeshIO.extract_gltf_mesh(metadata, buffer, nothing))
    lights = [
        Makie.PointLight(Makie.RGBf(150, 140, 124), Vec3f(-3, -5, 5)),
        Makie.PointLight(Makie.RGBf(55, 65, 82), Vec3f(4, -2, 4)),
        Makie.PointLight(Makie.RGBf(95, 95, 95), Vec3f(1, 4, 6)),
    ]
    world = Makie.Scene(; size, lights)
    Makie.mesh!(world, StudioLogo.cove();
                material=Hikari.Principled(; base_color=(0.17, 0.16, 0.15), roughness=0.45))
    Makie.mesh!(world, asset; model=transform)
    Makie.cam3d!(world)
    camera = Makie.cameracontrols(world)
    camera.fov[] = 30
    Makie.update_cam!(world, camera, Vec3f(2, -9, 4.2), Vec3f(0, 0, 1.7), Vec3f(0, 0, 1))
    return world
end

function app(; size=(512, 512), memory=576 << 20)
    return Bonito.App(; title="Hikari GLB viewer") do session
        D = Bonito.DOM
        busy = Bonito.Observable(false)
        status = Bonito.Observable("Choose a self-contained GLB file up to 32 MiB.")
        upload = Bonito.Observable(UInt8[])
        stop = Bonito.Observable(false)
        mount = D.div(; style="width:100%; overflow:hidden")
        canvas_title = "Hikari GLB " * session.id
        input = D.input(; type="file", accept=".glb,model/gltf-binary", disabled=busy,
            onchange=Bonito.js"""async event => {
                const input = event.currentTarget;
                const file = input.files[0];
                input.value = "";
                if (!file) return;
                if (!file.name.toLowerCase().endsWith(".glb") || file.size > $(MAX_UPLOAD_BYTES)) {
                    $(status).notify("Choose a GLB file up to 32 MiB.");
                    return;
                }
                input.disabled = true;
                try {
                    $(status).notify("Uploading GLB…");
                    // DataView is encoded as a MessagePack binary value.
                    $(upload).notify(new DataView(await file.arrayBuffer()));
                } catch (error) {
                    $(status).notify("Could not read file: " + error.message);
                    input.disabled = false;
                }
            }""")
        stop_button = D.button("Stop"; type="button", disabled=map(!, busy),
            onclick=Bonito.js"() => $(stop).notify(true)")
        Bonito.on(session.on_close) do _
            stop[] = true
        end
        Bonito.on(session, upload) do bytes
            busy[] && return
            busy[] = true
            stop[] = false
            upload[] = UInt8[]
            errormonitor(@async begin
                screen = device = nothing
                try
                    status[] = "Importing GLB…"
                    world = upload_scene(bytes, size)
                    stop[] && return
                    status[] = "Building WebGPU pipelines…"
                    device = Mantle.webgpudevice(session; memory, max_heap_size=128 << 20,
                                                max_canvas_scale=1, portable_compute=true)
                    stop[] && return
                    screen = RayMakie.Screen(world; device, visible=true, samples=1, accumulate=true,
                                             hw_accel=false, rasterize=false, denoise=true, title=canvas_title)
                    display(screen, world)
                    shown = Bonito.wait_for(; timeout=240) do
                        isopen(session) && !stop[] || return :closed
                        screen.frames_presented[] > 1 || !RayMakie.renderloop_running(screen)
                    end
                    shown === :closed && return
                    shown === :success && screen.frames_presented[] > 1 ||
                        error("Hikari did not present a frame")
                    mounted = Bonito.evaljs_value(session, Bonito.js"""(() => {
                        const viewport = [...document.querySelectorAll("canvas")].find(
                            node => node.getAttribute("aria-label") === $(canvas_title));
                        if (!viewport) return false;
                        const container = viewport.parentElement;
                        container.style.width = "100%";
                        container.style.height = "auto";
                        container.style.aspectRatio = $(size[1] / size[2]);
                        $(mount).append(container);
                        return true;
                    })()""")
                    mounted === true || error("The WebGPU canvas could not be mounted")
                    status[] = "Rendering · Drag to orbit, right-drag to pan, scroll to zoom."
                    while !stop[] && isopen(session) && RayMakie.renderloop_running(screen)
                        sleep(0.05)
                    end
                    if isopen(session)
                        status[] = stop[] ? "Stopped" : "Rendering stopped unexpectedly"
                    end
                catch error
                    if isopen(session) && !stop[]
                        status[] = error isa ArgumentError ? error.msg : "Hikari could not render this GLB."
                        if !(error isa ArgumentError)
                            @error "Live GLB render failed" exception=(error, catch_backtrace())
                        end
                    end
                finally
                    try
                        screen === nothing || close(screen)
                    finally
                        try
                            device === nothing || Mantle.retire!(device)
                        finally
                            if isopen(session)
                                stop[] && (status[] = "Stopped")
                                busy[] = false
                            end
                        end
                    end
                end
            end)
        end
        return D.main(
            D.h1("Hikari GLB viewer"),
            D.p("Open a model in the live Julia renderer."),
            D.label("GLB model ", input),
            stop_button,
            D.p(status; role="status"),
            mount;
            style="max-width:$(size[1])px; margin:1rem auto; padding:0 1rem; font-family:system-ui,sans-serif",
        )
    end
end

end
