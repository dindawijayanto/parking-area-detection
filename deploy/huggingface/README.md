---
title: ParkirVision
emoji: P
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
short_description: Bird's-Eye View motorcycle parking occupancy & two-stage segmentation monitor
---

# ParkirVision (Docker Space)

Containerized live BEV + Video Asli motorcycle parking monitor combining Stage 1 (`SegFormer-B0 + LRASPP` ensemble, DeepLabV3, XGBoost V1/V4, Random Forest, PCD) and Stage 2 (`Temporal + LogReg/XGBoost` driving-aisle separator).
