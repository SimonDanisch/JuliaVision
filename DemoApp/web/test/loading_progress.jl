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
                window.fetch = async function (url, ...options) {
                    if (String(url).includes('/store/') && String(url).includes('.bin')) await delay(120);
                    return fetchOriginal.call(this, url, ...options);
                };
                const compile = GPUDevice.prototype.createComputePipelineAsync;
                GPUDevice.prototype.createComputePipelineAsync = async function (...args) {
                    await delay(120);
                    return compile.apply(this, args);
                };
                const visibleStages = new Set();
                const deadline = Date.now() + 60000;
                toggle.click();
                while (toggle.dataset.running === 'true' && Date.now() < deadline) {
                    await new Promise(resolve => requestAnimationFrame(resolve));
                    if (!spinner.hidden) visibleStages.add(status.textContent);
                }
                if (status.textContent !== 'Complete' || !spinner.hidden)
                    throw new Error('Neural LUT did not finish: ' + status.textContent);
                for (const phase of ['Downloading shaders and data…', 'Compiling shaders…', 'Setting up model…']) {
                    if (!visibleStages.has(phase)) throw new Error('Missing phase: ' + phase);
                }
                return [...visibleStages];
            })()
        """
        println("Model loading stages visible with the spinner: ", ElectronCall.@js win js)
    finally
        close(app)
    end
end
