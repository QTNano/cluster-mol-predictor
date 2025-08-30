OUTFOLDER='out'

python3 adspt.py build_dataset fhi-aims cutsoap Data $OUTFOLDER --dspath settings/soap.json --testpct 5 --rmcorr 95 --delpospes --skip --seed 5
python3 adspt.py train mlp $OUTFOLDER/train_features.csv $OUTFOLDER/train_property.csv $OUTFOLDER --scaledata --hppath settings/mlp.json
python3 adspt.py predict $OUTFOLDER/trained_mlp.bin $OUTFOLDER/test_features.csv $OUTFOLDER/trained_scaler.bin $OUTFOLDER/output_mlp.csv

OUTFOLDER='skip_seed'

python3 adspt.py build_dataset fhi-aims cutsoap Data $OUTFOLDER --dspath settings/soap.json --testpct 5 --rmcorr 95 --delpospes --skip --seed 5
python3 adspt.py train mlp $OUTFOLDER/train_features.csv $OUTFOLDER/train_property.csv $OUTFOLDER --scaledata --hppath settings/mlp.json
python3 adspt.py predict $OUTFOLDER/trained_mlp.bin $OUTFOLDER/test_features.csv $OUTFOLDER/trained_scaler.bin $OUTFOLDER/output_mlp.csv
