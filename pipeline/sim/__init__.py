"""Simulated ground truth for pretraining the in-between model.

sky.py      sky models whose brightness is known at any moment (pulsar wind nebulae with whipping
            jets, and expanding supernova remnant shells)
spectra.py  photon spectra turned into the 8 model energy bands
observe.py  what Chandra would record: blur, chips, exposure, fading soft response, noise, pile-up
make.py     writes simulated sets to data/ml/sim-<kind>-<seed>/ in the same layout as epochs.py
preview.py  pictures and animations of the truth and the simulated photons
"""
