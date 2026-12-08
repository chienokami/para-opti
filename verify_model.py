"""Load the selected archived surrogate and verify a finite forward prediction."""
import json
import numpy as np
import run_refined_mesh_experiments as experiment

def main():
    experiment.initialize()
    data = experiment.load_data()
    selected = json.loads((experiment.gw.RESULTS_DIR/'selected_models.json').read_text())['forward']
    model = experiment.restore_forward(selected)
    prediction = experiment.predict_forward(model, data['parameters'][0])
    if prediction.shape != (126,) or not np.isfinite(prediction).all():
        raise ValueError('Invalid checkpoint prediction')
    print(f"Loaded {selected['key']}: finite response with {prediction.size} components")

if __name__ == '__main__':
    main()
