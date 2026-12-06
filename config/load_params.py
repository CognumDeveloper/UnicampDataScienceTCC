import yaml

def load_params(chave: str) -> dict[str, float | int]:
    with open("config/params.yaml", "r") as f:
        params = yaml.safe_load(f)
    return params[chave]