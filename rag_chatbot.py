from transformers import pipeline, AutoTokenizer, AutoModel
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
import re

class AdvancedRAGChatbot:
    def __init__(self):
        print("Loading AI models...")
        
        # Initialize the text generator
        self.generator = pipeline(
            "text-generation", 
            model="microsoft/DialoGPT-large",
            temperature=0.7,
            device=0 if torch.cuda.is_available() else -1
        )
        
        # Enhanced knowledge base with more comprehensive information
        self.documents = self.create_knowledge_base()
        
        # Load sentence transformer for better embeddings
        model_name = 'sentence-transformers/all-MiniLM-L6-v2'
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Precompute document embeddings
        print("Indexing knowledge base...")
        self.doc_embeddings = self.get_embeddings(self.documents)
        
        print("RAG Chatbot ready! 🤖\n")
    
    def create_knowledge_base(self):
        """Create a comprehensive knowledge base"""
        return [
            # Astronomy and Planets
            "Jupiter is the largest planet in our solar system with a diameter of 139,820 km. It's a gas giant with a prominent Great Red Spot, a giant storm that has been raging for centuries. Jupiter has 95 known moons, including Ganymede, the largest moon in the solar system.",
            
            "Saturn is the second-largest planet known for its spectacular ring system made of ice particles, rocks, and dust. The rings extend up to 282,000 km from the planet. Saturn has at least 146 moons, with Titan being the largest and having a thick atmosphere.",
            
            "Earth is the third planet from the Sun and the only astronomical object known to harbor life. It has a diameter of 12,742 km and one natural satellite, the Moon. Earth's atmosphere contains 21% oxygen and its surface is 71% water.",
            
            "Mars is called the Red Planet due to iron oxide (rust) on its surface. It has a thin atmosphere composed mostly of carbon dioxide. Mars has two small moons, Phobos and Deimos, and features the largest volcano in the solar system, Olympus Mons.",
            
            "Venus is the second planet from the Sun and the hottest planet with surface temperatures reaching 462°C. It has a thick, toxic atmosphere of carbon dioxide with clouds of sulfuric acid. Venus is often called Earth's sister planet due to similar size and mass.",
            
            "Mercury is the smallest and innermost planet in the solar system. It has no atmosphere to retain heat, leading to extreme temperature variations from 430°C during the day to -180°C at night. Mercury has a large iron core and a heavily cratered surface.",
            
            # Artificial Intelligence
            "Artificial Intelligence (AI) refers to the simulation of human intelligence in machines programmed to think and learn like humans. AI can be categorized into narrow AI (designed for specific tasks) and general AI (theoretical AI with human-like cognitive abilities).",
            
            "Machine Learning is a subset of AI that enables systems to learn and improve from experience without being explicitly programmed. It includes supervised learning (labeled data), unsupervised learning (unlabeled data), and reinforcement learning (reward-based learning).",
            
            "Deep Learning uses artificial neural networks with multiple layers to process data and make decisions. Convolutional Neural Networks (CNNs) are used for image recognition, while Recurrent Neural Networks (RNNs) are used for sequential data like text and speech.",
            
            "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language. Applications include chatbots, translation services, sentiment analysis, and voice assistants like Siri and Alexa.",
            
            # Programming and Technology
            "Python is a high-level, interpreted programming language known for its simplicity and readability. It's widely used in web development, data science, artificial intelligence, scientific computing, and automation. Python emphasizes code readability with its notable use of significant whitespace.",
            
            "JavaScript is a programming language primarily used for web development to create interactive effects within web browsers. It enables dynamic content updates, multimedia control, and responsive user interfaces. JavaScript can be used on both client-side and server-side (Node.js).",
            
            "Java is a class-based, object-oriented programming language designed to have as few implementation dependencies as possible. It follows the 'write once, run anywhere' principle, meaning compiled Java code can run on all platforms without recompilation.",
            
            "HTML (HyperText Markup Language) is the standard markup language for documents designed to be displayed in a web browser. It defines the structure of web content. CSS (Cascading Style Sheets) is used to describe the presentation of HTML documents.",
            
            # Science and General Knowledge
            "The Solar System formed 4.6 billion years ago from the gravitational collapse of a giant interstellar molecular cloud. It consists of the Sun, eight planets, five dwarf planets, and numerous moons, asteroids, and comets.",
            
            "Climate Change refers to long-term shifts in temperatures and weather patterns primarily caused by human activities like burning fossil fuels, deforestation, and industrial processes. This leads to global warming, rising sea levels, and extreme weather events.",
            
            "Renewable Energy comes from natural sources that are constantly replenished, including solar power, wind power, hydroelectric power, geothermal energy, and biomass. These energy sources have lower environmental impact compared to fossil fuels."
        ]
    
    def get_embeddings(self, texts):
        """Convert texts to embeddings using sentence transformers"""
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt", max_length=512)
        with torch.no_grad():
            outputs = self.model(**inputs)
        # Use mean pooling to get sentence embeddings
        embeddings = self.mean_pooling(outputs, inputs['attention_mask'])
        return embeddings.numpy()
    
    def mean_pooling(self, model_output, attention_mask):
        """Apply mean pooling to get sentence embeddings"""
        token_embeddings = model_output[0]
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def retrieve_relevant_info(self, question, top_k=3):
        """Retrieve most relevant documents for the question"""
        question_embedding = self.get_embeddings([question])
        similarities = cosine_similarity(question_embedding, self.doc_embeddings)[0]
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        relevant_docs = []
        for i in top_indices:
            if similarities[i] > 0.3:  # Similarity threshold
                relevant_docs.append(self.documents[i])
        
        return relevant_docs, similarities[top_indices[0]]  # Return docs and best similarity score
    
    def generate_answer(self, question):
        """Generate answer using retrieved information"""
        # Retrieve relevant information
        context_docs, similarity_score = self.retrieve_relevant_info(question)
        
        if not context_docs:
            return "I don't have enough specific information to answer that question accurately. Could you try asking about planets, AI, programming, or general science topics?"
        
        context = " ".join(context_docs)
        
        # Create enhanced prompt
        prompt = f"""Based on the following verified information:

{context}

Question: {question}

Please provide a comprehensive, accurate, and well-structured answer. If the information doesn't fully address the question, acknowledge the limitations.

Answer:"""
        
        try:
            response = self.generator(
                prompt,
                max_length=250,
                temperature=0.7,
                do_sample=True,
                repetition_penalty=1.2,
                no_repeat_ngram_size=3,
                early_stopping=True,
                pad_token_id=50256,
                num_return_sequences=1
            )
            
            answer = response[0]['generated_text'].split("Answer:")[-1].strip()
            
            # Clean up the answer
            answer = re.sub(r'\s+', ' ', answer)  # Remove extra whitespace
            answer = re.sub(r'(\n\s*)+\n', '\n\n', answer)  # Clean up line breaks
            
            return answer
            
        except Exception as e:
            return f"I encountered an error while generating the response. Please try again with a different question."

    def chat(self):
        """Main chat interface"""
        print("🤖 Advanced RAG Chatbot")
        print("=" * 50)
        print("I can answer questions about:")
        print("• Planets & Astronomy 🌌")
        print("• Artificial Intelligence 🤖") 
        print("• Programming & Technology 💻")
        print("• Science & General Knowledge 🔬")
        print("Type 'quit' to exit\n")
        
        conversation_history = []
        
        while True:
            question = input("\nYou: ").strip()
            
            if question.lower() in ['quit', 'exit', 'bye']:
                print("🤖 Thank you for chatting! Goodbye! 👋")
                break
                
            if not question:
                continue
            
            print("🤖 Thinking...", end=" ", flush=True)
            answer = self.generate_answer(question)
            print("\r" + " " * 50, end="", flush=True)  # Clear "Thinking..." message
            
            print(f"\n🤖 Bot: {answer}")
            print("-" * 70)
            
            # Store conversation
            conversation_history.append(f"User: {question}")
            conversation_history.append(f"Bot: {answer}")

# Initialize and run the chatbot
if __name__ == "__main__":
    try:
        rag_bot = AdvancedRAGChatbot()
        rag_bot.chat()
    except KeyboardInterrupt:
        print("\n\n🤖 Chatbot session ended by user. Goodbye! 👋")
    except Exception as e:
        print(f"\n❌ Error initializing chatbot: {e}")