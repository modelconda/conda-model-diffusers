# conda-model-diffusers

The Diffusers adapter for [conda-model](https://github.com/modelconda/conda-model). It runs a Diffusers text-to-image pipeline.

`conda-model-core` reads the installed model pointer, verifies the weights, and runs this adapter as
`python -I -m conda_model_diffusers` in the model's environment. The adapter does the Diffusers-specific work and
reports progress and errors in the same format as every other engine.

Users don't install this package directly. The `diffusers-engine` package in
[modelconda/recipes](https://github.com/modelconda/recipes) depends on it together with `diffusers` and PyTorch, and
a model build that needs Diffusers depends on that engine.

## Develop

```bash
pixi run --locked --environment dev check
```

The tests stub diffusers, so they run without a GPU or model weights. Until `conda-model-core` 0.2.0 is
released, the workspace installs it from the `modelconda/conda-model` repository.
