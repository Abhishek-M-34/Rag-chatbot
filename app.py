from flask import Flask, render_template, request, jsonify
from transformers import pipeline
import os

app = Flask(__name__)

# Load the chatbot model
print("Loading AI model...")
chatbot = pipeline("text-generation", model="microsoft/DialoGPT-small")
print("Model loaded successfully!")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        user_input = request.json['message']
        
        # Generate response
        response = chatbot(
            user_input, 
            max_length=150, 
            temperature=0.7, 
            pad_token_id=50256,
            do_sample=True
        )
        
        bot_response = response[0]['generated_text']
        
        # Clean the response - remove the input text if it's included
        if user_input in bot_response:
            bot_response = bot_response.replace(user_input, "").strip()
        
        return jsonify({'response': bot_response})
    
    except Exception as e:
        return jsonify({'response': f"Sorry, I encountered an error: {str(e)}"})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)