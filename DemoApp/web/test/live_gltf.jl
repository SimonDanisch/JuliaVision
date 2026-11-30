using Base64, Bonito, ElectronCall, JSON3, Mantle, PNGFiles

include(joinpath(@__DIR__, "..", "live_gltf.jl"))

function smoke_live_gltf(paths; port=9348)
    server = Bonito.Server(LiveGLTF.app(), "127.0.0.1", port)
    browser = nothing
    try
        ext = Base.get_extension(Mantle, :MantleWebGPUExt)
        browser = ElectronCall.Application(; additional_electron_args=ext.electron_args())
        win = ElectronCall.Window(browser, "http://127.0.0.1:$port/"; width=640, height=820)
        evaluate(js) = ElectronCall.@js win js
        status() = evaluate("document.querySelector('[role=status]').textContent")
        ready() = evaluate("!document.querySelector('input[type=file]').disabled")
        evaluate("""
            (() => {
                const upload = document.querySelector('input[type=file]');
                const files = new DataTransfer();
                files.items.add(new File([new Uint8Array(24)], 'invalid.glb'));
                upload.files = files.files;
                upload.dispatchEvent(new Event('change'));
                return true;
            })()
        """)
        @assert timedwait(() -> ready() && occursin("glTF 2.0", status()), 20; pollint=0.1) == :ok status()
        for path in paths
            file = JSON3.write(abspath(path))
            ElectronCall.run(browser, """
                (async () => {
                    const wc = require('electron').BrowserWindow.fromId($(win.id)).webContents;
                    wc.debugger.attach('1.3');
                    try {
                        const { root } = await wc.debugger.sendCommand('DOM.getDocument');
                        const { nodeId } = await wc.debugger.sendCommand('DOM.querySelector', {
                            nodeId: root.nodeId, selector: 'input[type=file]',
                        });
                        await wc.debugger.sendCommand('DOM.setFileInputFiles', {nodeId, files:[$file]});
                    } finally { wc.debugger.detach(); }
                })()
            """)
            @assert timedwait(() -> startswith(status(), "Rendering ·") ||
                                    startswith(status(), "Hikari could not"), 240; pollint=0.2) == :ok status()
            @assert startswith(status(), "Rendering ·") status()
            rect = JSON3.write(evaluate("""
                (() => {
                    const box = document.querySelector('main canvas').getBoundingClientRect();
                    const [x,y,width,height] = [box.x,box.y,box.width,box.height].map(Math.round);
                    return {x,y,width,height};
                })()
            """))
            evaluate("globalThis.uploadScreenshot = null; true")
            ElectronCall.run(browser, """
                {
                    const wc = require('electron').BrowserWindow.fromId($(win.id)).webContents;
                    wc.capturePage($rect).then(image => wc.executeJavaScript(
                        "globalThis.uploadScreenshot = " + JSON.stringify(image.toPNG().toString('base64'))));
                }
                null
            """)
            @assert timedwait(() -> evaluate("typeof globalThis.uploadScreenshot === 'string'"), 10) == :ok
            png = evaluate("globalThis.uploadScreenshot")
            pixels = PNGFiles.load(IOBuffer(base64decode(png)))
            @assert length(Set(pixels)) > 64 "Expected a visible render of $path"
            evaluate("document.querySelector('button').click(); true")
            @assert timedwait(() -> ready() && status() == "Stopped", 25; pollint=0.2) == :ok status()
            @assert evaluate("document.querySelector('main canvas') === null")
            println("Uploaded, rendered, and stopped ", basename(path))
        end
    finally
        try
            browser === nothing || close(browser)
        finally
            close(server)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    isempty(ARGS) && error("Pass one or more local GLB test files")
    smoke_live_gltf(ARGS)
end
