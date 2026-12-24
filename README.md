# A Robot Arm That Learns What Its Model Misses

Learned residual dynamics with an uncertainty gate, compared with classical adaptive control.

A model-based controller tracks well only if its model is right. When a robot arm carries an unknown load, or its friction changes, it is not. This project trains a neural network to predict the missing torque from a few seconds of motion, lets the controller notice when the network is outside what it has seen, and compares the result with well-tuned classical controllers.

**Status:** in progress. The question, hypotheses, methods and milestones are in [docs/plan.md](docs/plan.md). Results are added here as the milestones are finished.

## License

[MIT](LICENSE)
