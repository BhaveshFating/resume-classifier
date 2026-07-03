import string
from flask import Flask, request, render_template
import joblib
from nltk.corpus import stopwords

app = Flask(__name__)

# 1. We MUST redefine the exact text processing function here 
# so joblib can unpickle and execute the model pipeline correctly.
def text_process(mess):
    nopunc = [char for char in mess if char not in string.punctuation]
    nopunc = ''.join(nopunc)
    return [word for word in nopunc.split() if word.lower() not in stopwords.words('english')]

import sys
sys.modules['__main__'].text_process = text_process

# 2. Load the pre-trained pipeline model
model = joblib.load('resume_classifier_model.pkl')

@app.route('/')
def home():
    # Renders the front-end dashboard text area
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get the raw text pasted into the textarea
        resume_text = request.form['resume']
        
        # Make the prediction using our pipeline
        # Wrap the string in a list because the pipeline expects an iterable array of documents
        prediction = model.predict([resume_text])[0]
        
        # Send the output back to the UI dashboard
        return render_template('index.html', prediction_text=prediction)

if __name__ == '__main__':
    app.run(debug=True)