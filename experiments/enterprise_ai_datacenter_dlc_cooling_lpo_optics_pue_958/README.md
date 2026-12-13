# Experiment `#958`: Enterprise AI Datacenter Liquid Cooling (`Air` vs. `RDHx` vs. `Cold-Plate DLC`) & `400G/800G` Interconnect (`DAC/LPO/DSP`) Sizer

Reproducible analytical model for `#958` (`#573` H5 Lab): evaluates upgrading from legacy air cooling (`PUE = 1.42`, `12.5%` thermal throttling + optical link-flap loss requiring `512× H200`) to `80–132 kW/rack` Direct-to-Chip Cold-Plate DLC (`PUE = 1.12`, `0%` throttling on `448× H200`) with in-rack `DAC` copper (`≤3m`) and Leaf-Spine `LPO` optics (`8.5W`), saving `-$4.82M` over 3 years.

```powershell
python experiments\enterprise_ai_datacenter_dlc_cooling_lpo_optics_pue_958\run.py
python -m unittest tests\test_enterprise_ai_datacenter_dlc_cooling_lpo_optics_pue_958.py
```
