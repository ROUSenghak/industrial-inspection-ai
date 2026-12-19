# A 90-second inspection demo

Open the exported HTML in your browser. The demo works offline. Introduce it as a replay of saved predictions.
Each policy uses the same detector scores. Changing the policy changes what happens to the part.

1. **Case 01, bent metal nut.** Start on Balanced. Point to the blue annotation on the left edge.
   The autoencoder passes the damaged part. The PatchCore-style map highlights that edge and the detector rejects the part.
   The blue line comes from the dataset. It is not a model prediction.
2. **Case 02, bent lead.** The PatchCore-style detector requests review. Its p-value is about 0.045.
   One of 43 held-out normal parts scored at least as high, so the rank is (1 + 1) / 44.
3. **Case 03, misplaced transistor.** The autoencoder catches this example and the PatchCore-style detector misses it.
   Switch to Cautious. The latter now sends the part for review. Scroll to the table and explain the workload.

[Verified] PatchCore-style decisions on the 100 transistor test images, including 40 defects and 60 normal parts.

| Policy | Defects passed | Defects reviewed | Defects rejected | Total reviews | Normal parts rejected |
|---|---:|---:|---:|---:|---:|
| Binary | 20 | 0 | 20 | 0 | 4 |
| Balanced | 4 | 16 | 20 | 19 | 4 |
| Cautious | 0 | 20 | 20 | 32 | 4 |

The extra 13 reviews catch four more defects and involve nine more normal parts. Zero missed defects applies
to these 40 defective samples only. The outcome of human review was not measured.

## Export on a prepared machine

From the repository root with Python 3.12 and NumPy installed, run the following command once.
Copy only the resulting HTML file to the presentation laptop.

```bash
python3 scripts/build_demo.py "$HOME/Industrial_Inspection_AI.html"
```

The exporter reads the saved plots from [notebook 04](../notebooks/04_benchmark.ipynb).
It checks the notebook revision to prevent incorrect alignment between images and scores.
It refuses to overwrite an existing export. Choose a new filename if needed.
Keep the export private because it embeds MVTec figures. No raw image folder or model is required.

## If someone asks for a live inspection

Use [Streamlit on the prepared machine](../README.md#inspection-app). Check for the **Live** label before demonstrating an
upload or a heatmap. Saved scores lets you inspect decisions without images, with no operator logging.
For a normal example use **Transistor**, **PatchCore-style**, **Balanced**, **Any (blind)** and sample **05**.
Reveal its label after the decision. Sample **01** goes to review, **04** is rejected and **27** is a missed defect
in the saved benchmark. These are shuffled sample numbers, separate from the HTML case numbers.
