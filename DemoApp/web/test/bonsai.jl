using ElectronCall, Mantle, Bonito

function smoke_bonsai(url; electron_args=String[])
    extension = Base.get_extension(Mantle, :MantleWebGPUExt)
    app = ElectronCall.Application(;
        additional_electron_args=[extension.electron_args(); electron_args])
    try
        window = ElectronCall.Window(app, url; width=470, height=900)
        js = raw"""
            (async () => {
                const card = document.querySelector('#qwen');
                const model = card.querySelector('[data-text-model]');
                const status = card.querySelector('[role=status]');
                const toggle = card.querySelector('[data-toggle]');
                const output = card.querySelector('[data-text-output]');
                const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
                if (model.value !== 'qwen.json') throw new Error('Qwen should be the default');
                const pick = value => {
                    model.value = value;
                    model.dispatchEvent(new Event('change'));
                };
                pick('bonsai.json');
                if (card.dataset.manifest !== 'bonsai.json' ||
                    !card.querySelector('[data-resources]').textContent.includes('GB'))
                    throw new Error('Bonsai selection did not update the model and resource display');
                card.querySelector('[data-text-prompt]').value = 'What is 2 + 2? Answer with only the number.';
                toggle.click();
                if (!model.disabled) throw new Error('Model can change during generation');
                const deadline = Date.now() + 300000;
                while (toggle.dataset.running === 'true' && Date.now() < deadline) await wait(100);
                if (status.textContent !== 'Complete') throw new Error('Bonsai failed: ' + status.textContent);
                const answer = output.textContent.trim().replace(/[.!]$/, '');
                if (answer !== '4') throw new Error('Unexpected Bonsai answer: ' + answer);
                pick('qwen.json');
                if (card.dataset.manifest !== 'qwen.json' || !output.hidden || output.textContent)
                    throw new Error('Switching to Qwen retained the Bonsai result');
                return answer;
            })()
        """
        println("Bonsai selected, answered, and switched back to Qwen: ", ElectronCall.@js window js)
    finally
        close(app)
    end
end
