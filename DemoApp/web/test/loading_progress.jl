using ElectronCall, Mantle, Bonito

function smoke_loading_progress(url)
    ext = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(; additional_electron_args=ext.electron_args())
    try
        win = ElectronCall.Window(app, url; width=850, height=800)
        js = raw"""
            (async () => {
                const card = document.querySelector('[data-manifest="neurallut.json"]');
                const status = card.querySelector('[role=status]');
                const spinner = card.querySelector('.spinner');
                const toggle = card.querySelector('[data-toggle]');
                const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
                const fetchOriginal = window.fetch;
                let assetURL, assetRequests = 0, manifestRequests = 0;
                let waitingToRetry = false;
                window.fetch = async function (url, options) {
                    const path = new URL(url).pathname;
                    if (path.endsWith('/neurallut.json')) {
                        manifestRequests++;
                        if (waitingToRetry) return new Response(null, {
                            status: 503, headers: { 'Retry-After': '30' },
                        });
                        if (manifestRequests === 1) return new Response(null, { status: 503 });
                    }
                    if (path.includes('/store/') && path.includes('.bin')) {
                        assetURL ??= path;
                        if (path === assetURL) {
                            assetRequests++;
                            if (assetRequests === 1) return new Response(null, { status: 503 });
                            if (options.cache !== 'reload') throw new Error('Expected a fresh asset request');
                        }
                        await delay(120);
                    }
                    return fetchOriginal.call(this, url, options);
                };
                const compile = GPUDevice.prototype.createComputePipelineAsync;
                GPUDevice.prototype.createComputePipelineAsync = async function (...args) {
                    await delay(120);
                    return compile.apply(this, args);
                };
                const visibleStages = new Set();
                const stageChanges = new MutationObserver(records => {
                    for (const record of records) {
                        for (const node of record.addedNodes) visibleStages.add(node.textContent);
                    }
                });
                stageChanges.observe(status, { childList: true });
                const deadline = Date.now() + 60000;
                toggle.click();
                while (toggle.dataset.running === 'true' && Date.now() < deadline) {
                    await new Promise(resolve => requestAnimationFrame(resolve));
                    if (!spinner.hidden) visibleStages.add(status.textContent);
                }
                stageChanges.disconnect();
                if (status.textContent !== 'Complete' || !spinner.hidden)
                    throw new Error('Neural LUT did not finish: ' + status.textContent);
                if (manifestRequests !== 2 || assetRequests !== 2)
                    throw new Error('Expected one retry for the manifest and one for the asset');
                for (const phase of ['Downloading shaders and data…', 'Compiling shaders…', 'Setting up model…']) {
                    if (!visibleStages.has(phase)) throw new Error('Missing phase: ' + phase);
                }
                waitingToRetry = true;
                toggle.click();
                const stopDeadline = Date.now() + 2000;
                while (manifestRequests === 2 && Date.now() < stopDeadline) await delay(20);
                if (manifestRequests !== 3) throw new Error('Expected a second-run manifest request');
                await delay(50);
                toggle.click();
                while (toggle.dataset.running === 'true' && Date.now() < stopDeadline) await delay(20);
                if (status.textContent !== 'Stopped' || toggle.dataset.running === 'true')
                    throw new Error('Stop did not cancel the download retry');
                return [...visibleStages];
            })()
        """
        println("Recovered from two 503s, then cancelled a retry. Visible stages: ", ElectronCall.@js win js)
    finally
        close(app)
    end
end
