# RefLab-103 dataset card

**Full title:** RefLab-103: IEC 62552-3 Laboratory Energy-Test Recordings of 103 Household Refrigerators with ES 3794/2023 Energy-Label Annotations

**Where:** IEEE DataPort, DOI [10.21227/d8m4-8375](https://dx.doi.org/10.21227/d8m4-8375)

## What was measured

| Item | Value |
|---|---|
| Test method | IEC 62552-3, Edition 1.0 (2015-02) |
| Energy label | ES 3794/2023 (Egypt); class, IEE and daily energy issued by EOS (Egyptian Organization for Standardization and Quality) |
| Units | 103 household refrigerators and refrigerator-freezers, tested over two years |
| Chamber | Four units tested at the same time; set-points 16, 25 or 32 °C available. This campaign: 100 units at a nominal 25 °C (mean measured ambient 25.2 °C), 3 units (15, 18, 48) with a nominal 16 °C in their configuration (measured mean ambient 22.0–24.7 °C), none at 32 °C |
| Temperature sensors | PT100 resistance thermometers at the positions prescribed by IEC 62552-3, plus a PT100 ambient reference |
| Electrical | Power analyser: active power (W) and cumulative energy (Wh) |
| Sampling | All channels every 60 s on a common time base |
| Record length | 21.7–362.1 h (mean 106.7 h; 1,301–21,725 rows) |

## Folder layout

```
DataSet/
  cv_folds.csv            sample, class, fold, IEE value, Energy daily   (one row per unit)
  <sample id>/
    Recoerd_data.csv      Sample, Ambient, CH<nn> ..., Power, Energy     (one row per minute)
    Configuration.json    test and unit configuration (below)
    Label_GT.json         Class, "Compartments " (Dual/Single), "Sample  Type" (With/Without Defrost)
```

The file name `Recoerd_data.csv` and the keys `"Compartments "` and `"Sample  Type"` (with their extra spaces) are kept exactly as in the release, so that existing code keeps working.

### `Recoerd_data.csv`

| Column | Unit | Meaning |
|---|---|---|
| `Sample` | – | Row index (one row = `Sample Time` seconds) |
| `Ambient` | °C | Chamber ambient temperature |
| `CH<nn>` | °C | One PT100 channel. `Configuration.json` says which compartment each channel belongs to |
| `Power` | W | Active power |
| `Energy` | Wh | Cumulative energy since the start of the record |

### `Configuration.json`

| Key | Meaning |
|---|---|
| `RefType` | 0 = automatic defrost, 1 = no automatic defrost |
| `CompType` | 1 = two compartments, 0 = one compartment |
| `Ambient Temp` | Nominal ambient set-point of the test (a test parameter; the labels do not depend on it) |
| `Ambient Temp Sensor` | Channel used as ambient reference |
| `Vol` | Total volume (L) |
| `Sample Time` | Sampling interval (s) |
| `Compartments.A` / `.B` | `Compartment Temp [C]` (target), `Volume [L]`, `Num of Sensors`, `Channels` (`"CH nn": 1` marks a channel in use) |

### Labels

`cv_folds.csv` holds the official class (A–F), IEE (%) and daily energy (Wh/day) of each unit. Classes by IEE: A below 50 %, B 50–60 %, C 60–70 %, D 70–80 %, E 80–90 % (the grades of ES 3794/2023) and F above 90 %. IEE = annual consumption at 25 °C / maximum permitted annual consumption × 100.

| Class | Units | Two-compartment | Auto-defrost | IEE (%) min–max | Daily energy (Wh/day) min–max |
|---|---|---|---|---|---|
| A | 68 | 59 | 48 | 11.9–49.6 | 276–1481 |
| B | 9 | 3 | 5 | 53.3–60.0 | 733–1835 |
| C | 9 | 2 | 6 | 60.3–67.3 | 861–1293 |
| D | 7 | 3 | 4 | 71.3–78.8 | 1000–2394 |
| E | 5 | 3 | 1 | 84.8–86.7 | 902–2460 |
| F | 5 | 4 | 5 | 96.8–181.8 | 2689–3975 |

## What is not included, and why

The records do not identify any of the following:

- manufacturer or brand;
- model;
- production date or age;
- compressor type;
- how units were selected for testing.

This protects the laboratory's obligations of confidentiality and impartiality towards manufacturers.

All quantities that the test result depends on are released:

- the measured signals;
- volumes;
- target temperatures;
- configuration;
- ambient condition.

## Missing values

No record contains missing values: every channel has a value at every 1-min sample.
