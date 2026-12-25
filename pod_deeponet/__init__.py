"""POD-DeepONet surrogate for the structural analysis of thin concrete shells (ConcreteShellFEA).

Modules, in the order of the pipeline:
    preprocess  raw h5 files -> compact caches (run once)
    data        load the caches, node coordinates
    pod         POD basis and normalisation (fitted on the training shells only)
    model       the network
    train       training loop, checkpoints
    metrics     test errors, values of the paper
    plotting    figures
    evaluate    test errors and figures of a trained model
"""
