using Bonito, ElectronCall, Mantle, Base64
using JSON3: write as jsonwrite

function smoke_flux(url, output; weight_files=String[])
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
    try
        win = ElectronCall.Window(app, url; width=850, height=800)
        evaluate(js) = ElectronCall.@js win js
        @assert evaluate(raw"""
            (() => {
                const card = document.querySelector('[data-manifest="flux-klein.json"]');
                const button = card.querySelector("[data-toggle]");
                const status = card.querySelector("[role=status]");
                const prompt = card.querySelector("[data-text-prompt]");
                const stages = new Set();
                new MutationObserver(records => {
                    for (const record of records) {
                        for (const node of record.addedNodes) stages.add(node.textContent);
                    }
                }).observe(status, { childList: true });
                window.fluxTest = {
                    button, status, prompt, stages, canvas: card.querySelector("canvas"),
                };
                return true;
            })()
        """)
        status() = evaluate("fluxTest.status.textContent")
        stopped() = evaluate("fluxTest.button.dataset.running === 'false'")
        start() = evaluate("fluxTest.button.click(); true")
        if !isempty(weight_files)
            start()
            @assert timedwait(stopped, 10; pollint=0.1) == :ok status()
            @assert status() == "Download and select all FLUX model parts to start."
            ElectronCall.run(app, """
                (async () => {
                    const debug = require("electron").BrowserWindow.fromId($(win.id)).webContents.debugger;
                    debug.attach("1.3");
                    try {
                        const { root } = await debug.sendCommand("DOM.getDocument");
                        const { nodeId } = await debug.sendCommand("DOM.querySelector",
                            { nodeId: root.nodeId, selector: '[data-flux-weights]' });
                        await debug.sendCommand("DOM.setFileInputFiles", { nodeId, files: $(jsonwrite(weight_files)) });
                    } finally {
                        debug.detach();
                    }
                    return true;
                })()
            """)
            @assert timedwait(() -> evaluate("document.querySelector('[data-flux-weights]').files.length") ==
                                    length(weight_files), 15; pollint=0.1) == :ok
        end
        start()
        @assert timedwait(() -> occursin(r"Downloading|Reading model weights|Setting up model", status()),
                          20; pollint=0.1) == :ok status()
        start()
        @assert timedwait(stopped, 15; pollint=0.1) == :ok status()
        @assert status() == "Stopped" status()
        function generate()
            start()
            previous = ""
            result = timedwait(420; pollint=0.5) do
                current = status()
                if current != previous
                    println("FLUX browser: ", current)
                    flush(stdout)
                    previous = current
                end
                stopped()
            end
            @assert result == :ok status()
            @assert status() == "Complete" status()
            @assert evaluate("!fluxTest.canvas.hidden && fluxTest.canvas.width === 256 && fluxTest.canvas.height === 256")
            return base64decode(evaluate("fluxTest.canvas.toDataURL('image/png').split(',')[1]"))
        end
        first = generate()
        evaluate("fluxTest.prompt.value = 'An aqua sailboat under an orange sky, flat vector illustration'; true")
        second = generate()
        @assert first != second "Changing the prompt left the generated image identical"
        @assert evaluate(raw"""
            [...fluxTest.stages].some(stage => stage.startsWith("Encoding prompt")) &&
            fluxTest.stages.has("Denoising · 4 of 4") && fluxTest.stages.has("Decoding image…")
        """)
        mkpath(output)
        write(joinpath(output, "browser-fox.png"), first)
        write(joinpath(output, "browser-sailboat.png"), second)
        println("FLUX generated two distinct 256 × 256 images after an interrupted run")
    finally
        close(app)
    end
end
