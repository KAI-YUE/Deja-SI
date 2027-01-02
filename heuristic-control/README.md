# Heuristic control

Programs that steer without a neural network.

| Task | Our program | Neural networks |
|---|---|---|
| [HorizontalCAS](HorizontalCAS): aircraft collision avoidance | 1,260 hits in 10,000 late encounters, safety proved in Lean for a straight-flying intruder | 2,041 hits |
| [NeedleRegrasp](NeedleRegrasp): surgical needle handover, simulated | 100% on the original task, 87 to 100% with our disturbances | 78.5% and 3 to 68% |
| [Fetch](Fetch): robot arm that reaches, pushes, picks and slides | Slide -26.76, Pick and place -9.31, Reach -1.62, Push -9.34 | -29.21, -9.33, -1.66, -8.80 |
| [RESCO](RESCO): traffic lights on six simulated German street maps, seconds of delay per car | 13.8 to 131.9, lowest mean on 3 of 6 maps | IDQN, best of its runs: 13.5 to 272.3, lowest on the other 3 |
