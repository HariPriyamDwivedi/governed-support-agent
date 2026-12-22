import os

# LiteLLM downloads its model price list on import unless told to use the
# bundled copy. Tests must never touch the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
