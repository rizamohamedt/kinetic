# Articulated furniture

Generate a standalone MuJoCo XML scene by ID. The four mechanisms are a drawer, a hinged cabinet door, a sliding door and a chest with a hinged lid. Width ranges from 35 to 80 cm, depth from 30 to 65 cm and height from 25 to 65 cm, in 5 cm increments. This yields 2,880 dimensional variants of four templates.

```sh
python -m studio_engine.catalogue.assets "open drawer-50x40x35" drawer.xml
python -m studio_engine.catalogue.assets "close chest-65x45x30" chest.xml
python -m studio_engine.catalogue.verify
```

Load the XML and reset to keyframe zero to apply the initial pose and target. Only exact IDs and the verbs open and close are accepted. A missing dimension or unknown identifier raises an error. No fallback replaces one item with another.

With MuJoCo 4.2.0, [all 2,880 variants](checks.csv) reached both endpoints in separate three-second tests. Normalized endpoint error had to stay below 5% and final absolute joint speed below 0.01 m/s or rad/s. Each joint has a position actuator. This tests the mechanisms under direct drive. It does not measure robot grasp success, free-form language understanding or the diversity of independently modeled objects.
