"""diffusers adapter for conda-model packages (the ``text-to-image`` task).

Installed into an environment by ``diffusers-engine``. The base runtime never imports this package:
it runs ``python -I -m conda_model_diffusers generate ...`` with the target environment's Python
(see ``cli``). The adapter arranges the verified flat weights into the pipeline tree diffusers loads
(``layout``), validates the generation request (``generation``) and runs the stock diffusers library
in-process, hard-offline (``driver``).
"""
