"""
Character-Level RNN Text Generation Model
==========================================
A recurrent neural network (RNN) that learns character-level patterns
from handwritten text examples and generates new text based on learned patterns.

Techniques Used:
- LSTM (Long Short-Term Memory) RNN
- Character-level tokenization
- Temperature-based sampling for text generation
- Sequence-to-sequence learning
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')


class CharacterLevelRNN:
    """Character-level RNN for text generation"""
    
    def __init__(self, sequence_length=100, embedding_dim=128, lstm_units=256):
        """
        Initialize the character-level RNN model
        
        Args:
            sequence_length: Length of input sequences
            embedding_dim: Embedding dimension
            lstm_units: Number of LSTM units
        """
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.model = None
        self.char_to_idx = None
        self.idx_to_char = None
        self.vocab_size = None
        self.history = None
        
    def build_dataset(self):
        """Build a dataset of handwritten-like text examples"""
        handwritten_text_examples = [
            # Handwritten note examples
            "The quick brown fox jumps over the lazy dog. The dog was sleeping peacefully under the old oak tree.",
            "Dear John, I hope this letter finds you well. I have been thinking about our conversation last week.",
            "My dear, the weather is beautiful today. The sun is shining brightly and the birds are singing sweetly.",
            "Remember to pick up the groceries on your way home. Milk, eggs, bread, and cheese are needed for dinner.",
            "The old library was filled with ancient books and dusty shelves. The smell of aged paper filled the air.",
            "She walked through the quiet garden, admiring the colorful flowers blooming in spring.",
            "It was a dark and stormy night. The wind howled through the empty streets of the small town.",
            "The manuscript was carefully preserved in the museum. Visitors marveled at the intricate handwriting.",
            "Every morning, I write in my journal about my dreams and hopes for the future.",
            "The handwritten letters were stacked neatly in the wooden box, each one telling a story from the past.",
            "Writing by hand connects us to history. Every letter, every word carries emotion and meaning.",
            "The artist's notebook contained sketches and notes about upcoming exhibitions and creative ideas.",
            "Long ago, before computers and digital devices, people wrote letters to stay connected.",
            "The journal entries revealed intimate thoughts about love, loss, and personal growth over many years.",
            "Calligraphy is the art of beautiful writing. Each stroke requires patience, practice, and dedication.",
            "The old postcard showed a handwritten message from a traveler in a distant land many decades ago.",
            "In the library archive, we found handwritten recipes passed down through generations of the family.",
            "The student took careful notes during the lecture, trying to capture every important point.",
            "A handwritten note is more personal than an email. It shows time and thoughtfulness.",
            "The detective discovered clues in the handwritten confession left at the crime scene.",
            "Throughout history, handwriting has been a way to preserve memories and share wisdom.",
            "The love letter was written in beautiful cursive on delicate, scented paper.",
            "Medical prescriptions were once written by hand. Doctors used their own unique handwriting.",
            "The autobiography was filled with handwritten annotations and personal reflections.",
            "Writing letters became a lost art in the age of instant messaging and social media.",
        ]
        
        # Combine all text examples
        text_data = " ".join(handwritten_text_examples)
        return text_data
    
    def prepare_data(self, text):
        """
        Prepare text data for training
        
        Args:
            text: Raw text string
            
        Returns:
            Tuple of (sequences, targets)
        """
        # Get unique characters and create mappings
        unique_chars = sorted(set(text))
        self.vocab_size = len(unique_chars)
        
        self.char_to_idx = {char: idx for idx, char in enumerate(unique_chars)}
        self.idx_to_char = {idx: char for idx, char in enumerate(unique_chars)}
        
        print(f"Vocabulary size: {self.vocab_size}")
        print(f"Total characters in dataset: {len(text)}")
        print(f"Unique characters: {''.join(unique_chars[:50])}...")
        
        # Convert text to indices
        text_indices = np.array([self.char_to_idx[char] for char in text])
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(len(text_indices) - self.sequence_length):
            seq = text_indices[i:i + self.sequence_length]
            target = text_indices[i + self.sequence_length]
            sequences.append(seq)
            targets.append(target)
        
        sequences = np.array(sequences)
        targets = np.array(targets)
        
        print(f"Number of sequences: {len(sequences)}")
        
        return sequences, targets
    
    def build_model(self):
        """Build the character-level RNN model"""
        self.model = Sequential([
            layers.Embedding(self.vocab_size, self.embedding_dim, 
                           input_length=self.sequence_length),
            layers.LSTM(self.lstm_units, return_sequences=True, 
                       dropout=0.2),
            layers.LSTM(self.lstm_units, dropout=0.2),
            layers.Dense(256, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(self.vocab_size, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("\nModel Architecture:")
        self.model.summary()
        
        return self.model
    
    def train(self, sequences, targets, epochs=50, batch_size=32, validation_split=0.2):
        """
        Train the character-level RNN model
        
        Args:
            sequences: Input sequences
            targets: Target characters
            epochs: Number of training epochs
            batch_size: Batch size for training
            validation_split: Validation split ratio
        """
        early_stop = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )
        
        self.history = self.model.fit(
            sequences, targets,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            callbacks=[early_stop],
            verbose=1
        )
        
        return self.history
    
    def generate_text(self, start_string, length=500, temperature=0.7):
        """
        Generate text using the trained model
        
        Args:
            start_string: Starting string for generation
            length: Length of generated text
            temperature: Temperature for sampling (higher = more random)
            
        Returns:
            Generated text string
        """
        generated_text = start_string
        
        for _ in range(length):
            # Prepare input sequence
            input_seq = [self.char_to_idx.get(char, 0) for char in generated_text[-self.sequence_length:]]
            
            # Pad if necessary
            if len(input_seq) < self.sequence_length:
                input_seq = [0] * (self.sequence_length - len(input_seq)) + input_seq
            
            # Predict next character
            input_array = np.array([input_seq])
            predictions = self.model.predict(input_array, verbose=0)[0]
            
            # Apply temperature
            predictions = np.log(predictions + 1e-10) / temperature
            predictions = np.exp(predictions) / np.sum(np.exp(predictions))
            
            # Sample next character
            next_idx = np.random.choice(len(predictions), p=predictions)
            next_char = self.idx_to_char.get(next_idx, '?')
            
            generated_text += next_char
        
        return generated_text
    
    def plot_training_history(self):
        """Plot training history"""
        if self.history is None:
            print("No training history available")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss plot
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        # Accuracy plot
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100, bbox_inches='tight')
        print("\nTraining history plot saved as 'training_history.png'")
        plt.show()


def main():
    """Main function to train and generate text"""
    print("=" * 80)
    print("CHARACTER-LEVEL RNN TEXT GENERATION")
    print("=" * 80)
    
    # Initialize model
    print("\n[1] Initializing Character-Level RNN...")
    rnn = CharacterLevelRNN(
        sequence_length=100,
        embedding_dim=128,
        lstm_units=256
    )
    
    # Build dataset
    print("\n[2] Building handwritten text dataset...")
    text_data = rnn.build_dataset()
    
    # Prepare data
    print("\n[3] Preparing data for training...")
    sequences, targets = rnn.prepare_data(text_data)
    
    # Build model
    print("\n[4] Building RNN model architecture...")
    rnn.build_model()
    
    # Train model
    print("\n[5] Training the model...")
    rnn.train(sequences, targets, epochs=50, batch_size=32, validation_split=0.2)
    
    # Plot training history
    print("\n[6] Plotting training history...")
    rnn.plot_training_history()
    
    # Generate text samples
    print("\n" + "=" * 80)
    print("TEXT GENERATION SAMPLES")
    print("=" * 80)
    
    start_strings = [
        "The",
        "She",
        "A handwritten",
        "In the",
        "Writing"
    ]
    
    temperatures = [0.5, 0.7, 1.0]
    
    for start_str in start_strings:
        print(f"\n--- Starting with: '{start_str}' ---")
        for temp in temperatures:
            print(f"\nTemperature: {temp}")
            generated = rnn.generate_text(start_str, length=200, temperature=temp)
            print(generated)
            print("-" * 40)
    
    print("\n" + "=" * 80)
    print("GENERATION COMPLETE")
    print("=" * 80)
    print("\nNotes:")
    print("- Lower temperature (0.5) = more conservative, repetitive text")
    print("- Medium temperature (0.7) = balanced between diversity and coherence")
    print("- Higher temperature (1.0) = more creative, diverse text")
    print("\nThe model learns character-level patterns from handwritten examples")
    print("and generates new text based on these learned patterns.")


if __name__ == "__main__":
    main()
