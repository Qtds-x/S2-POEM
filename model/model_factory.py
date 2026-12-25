def build_model(cfg):
    model_name = cfg.model.lower()
    if model_name == "s2poem_a":
        from model.S2POEM_A import S2PoemA
        return S2PoemA(cfg)
    if model_name == "s2poem_f":
        from model.S2POEM_F import S2PoemF
        return S2PoemF(cfg)
    raise ValueError(
        "Unknown model '{}'; choose 's2poem_a' or 's2poem_f'".format(model_name)
    )
