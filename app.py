import numpy as np
from flask import Flask, request, render_template
import pickle

# Create the flask app and point to the templates folder
app = Flask(__name__, template_folder='templates')

# Load the saved model
model = pickle.load(open('galaxy_model.pkl', 'rb'))

@app.route('/')
def home():
    # This route renders the input page (input.html)
    return render_template('input.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get all the feature values from the HTML form as a list of strings
    feature_values = [x for x in request.form.values()]
    
    # Convert the string values to floating point numbers
    features_as_floats = [np.float64(x) for x in feature_values]
    
    # Put the features into a numpy array in the correct shape for the model
    final_features = [np.array(features_as_floats)]

    # Make a prediction using the loaded model
    prediction = model.predict(final_features)

    # Decode the prediction (0 or 1) back to a readable name
    # We need to know which label is which. Usually, LabelEncoder sorts alphabetically.
    # So 'STARBURST' would be 0 and 'STARFORMING' would be 1.
    if prediction[0] == 1:
        output = 'STARFORMING'
    else:
        output = 'STARBURST'
        
    # Render the output page with the prediction result
    return render_template('output.html', prediction_text='This Galaxy is a: {}'.format(output))

if __name__ == "__main__":
    app.run(debug=True)