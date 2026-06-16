# BlueTempNet-IEEE-DATA-2024
If you use <code>data</code> or <code>code</code> in your project, please cite the following paper:

Please find our paper "Descriptor: A Temporal Multi-network Dataset of Social Interactions in Bluesky Social (BlueTempNet)"

at IEEE Data Descriptions (IEEE DATA)'24 ([PDF](https://ieeexplore.ieee.org/document/10706594))

```
@article{jeong2024descriptor,
  title={Descriptor: a temporal multi-network dataset of social interactions in bluesky social (bluetempnet)},
  author={Jeong, Ujun and Jiang, Bohan and Tan, Zhen and Bernard, H Russell and Liu, Huan},
  journal={IEEE Data Descriptions},
  volume={1},
  pages={71--79},
  year={2024},
  publisher={IEEE}
}
```

![Alt text](Dataset_Overview.png?raw=true "Title")
![Alt text](Platform_Interface.png?raw=true "Title")
## Local Project Notes

This local copy is being used for ranked temporal follow-link prediction on Bluesky data.

- Project summary and experiment findings: `docs/RANKED_LINK_PREDICTION_NOTES.md`
- Main implementation: `link_prediction/temporal_follow_prediction.py`
- Model comparison report: `outputs/task1_model_bakeoff/comparison_report.md`
- Report visualization notebook: `notebooks/task1_report_visualizations.ipynb`
- Output guide: `outputs/README.md`

## Reproducing the Local Runs

Before running the link prediction scripts, unzip the two dataset archives in `data/` so these folders exist:

- `data/networks_to_share/`
- `data/metadata_to_share/`

The `processed/` cache folder is intentionally not included. It is regenerated automatically from the extracted graph files.
