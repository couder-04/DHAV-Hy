# sprint_router

`conv_gru_policy.py` is the architecture of `submission/final.pt` (`DeployPolicy`). The other files build the
teacher it was distilled from: the sprint network, the low-speed network of `../aux_ppo/`, and the command
selection between them.

| file | what it is |
|---|---|
| `router.py` | `SprintRouter`: runs the sprint and low-speed networks every step and returns the one selected by the command; also the build script |
| `conv_gru_policy.py` | sprint network: conv encoder, GRU cell and MLP actor (`DeployPolicy`), 600 inputs, 16 outputs |
| `es_speed.py` | evolution-strategies tuner that set the sprint network's last layers in the CPU MuJoCo evaluator |

The low-speed network's architecture and training code are in `../aux_ppo/`.

Build the submission module from the two TorchScript networks:

```
python sprint_router/router.py <sprint.pt> <low.pt> submission/final.pt
```

Tune the sprint network (from the repository root, CPU, one worker per core):

```
python sprint_router/es_speed.py --pol <base final.pt> --dep <base deploy.yaml> --out <dir> \
    --workers 47 --sigma 0.03 --lr 0.02 --pairs 23 --hours 11.5
```
