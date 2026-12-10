"""Isaac Lab environments for Junji Lite v2. Importing this registers them with Gymnasium.

Import it only after Isaac Sim has started (AppLauncher), like every isaaclab task package.

    Junji-Lite2-Balance-v0          stay upright, follow speed/turn commands (state only, 100 Hz)
    Junji-Lite2-Vision-Avoid-v0     camera tasks (10 Hz on top of the balance layer) ...
    Junji-Lite2-Vision-Goto-v0
    Junji-Lite2-Vision-Line-v0
    Junji-Lite2-Vision-Follow-v0
    Junji-Lite2-Vision-Mixed-v0     ... and all four at once, one task per environment
"""
import gymnasium as gym

from . import agents

gym.register(
    id="Junji-Lite2-Balance-v0",
    entry_point=f"{__name__}.balance_env:JunjiLite2BalanceEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.balance_env:JunjiLite2BalanceEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:JunjiLite2BalancePPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
for _name in ("Avoid", "Goto", "Line", "Follow", "Mixed"):
    gym.register(
        id=f"Junji-Lite2-Vision-{_name}-v0",
        entry_point=f"{__name__}.vision_env:JunjiLite2VisionEnv",
        disable_env_checker=True,
        kwargs={"env_cfg_entry_point": f"{__name__}.vision_env:JunjiLite2Vision{_name}EnvCfg"},
    )
