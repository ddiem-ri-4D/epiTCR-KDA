"""The knowledge-distillation model behind epiTCR-KDA.

Distiller trains a small student network against a larger teacher, combining
the student loss, a KL divergence between their softened outputs, and an
attention-based feature-distillation term.
"""

import tensorflow as tf
from tensorflow import keras

# Create the Distiller class
class Distiller(keras.Model):
    def __init__(self, student, teacher):
        super(Distiller, self).__init__()
        self.student = student
        self.teacher = teacher

    def compile(
        self,
        optimizer,
        metrics,
        student_loss_fn,
        distillation_loss_fn,
        alpha=0.1,
        beta=200,
        temperature=10,
    ):
        super(Distiller, self).compile(optimizer=optimizer, metrics=metrics)
        self.student_loss_fn = student_loss_fn
        self.distillation_loss_fn = distillation_loss_fn
        self.alpha = alpha
        self.beta = beta
        self.temperature = temperature

    def train_step(self, data):
        # Unpack the data
        x, y = data

        # Forward pass through the teacher model
        teacher_predictions = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            # Forward pass through the student model
            student_predictions = self.student(x, training=True)

            # Compute the student loss
            student_loss = self.student_loss_fn(y, student_predictions)

            # Compute the distillation loss
            distillation_loss = self.distillation_loss_fn(
                keras.activations.softmax(teacher_predictions / self.temperature, axis=1),
                keras.activations.softmax(student_predictions / self.temperature, axis=1),
            )
            
            # Calculate attention-based feature distillation loss
            afd_loss = self.attention_based_feature_distillation(teacher_predictions, student_predictions)
            loss = (1 - self.alpha) * student_loss + self.alpha * distillation_loss + self.beta * afd_loss

        # Compute the gradients
        trainable_vars = self.student.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)

        # Update the student model's weights
        self.optimizer.apply_gradients(zip(gradients, trainable_vars))

        # Update the metrics
        self.compiled_metrics.update_state(y, student_predictions)

        # Return a dictionary of metrics
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        # Unpack the data
        x, y = data

        # Convert labels to binary format
        y_binary = tf.cast(y < 5, dtype=tf.float32)  # Example threshold for binary classification

        # Compute predictions
        y_prediction = self.student(x, training=False)

        # Calculate the loss
        student_loss = self.student_loss_fn(y_binary, y_prediction)

        # Update the metrics
        self.compiled_metrics.update_state(y_binary, y_prediction)

        # Return a dict of performance
        results = {m.name: m.result() for m in self.metrics}
        results.update({"student_loss": student_loss})
        return results
    
    def attention_based_feature_distillation(self, teacher_features, student_features):
        similarity_matrix = self.calculate_similarity(teacher_features, student_features)
        afd_loss = self.compute_afd_loss(similarity_matrix)
        return afd_loss

    def calculate_similarity(self, teacher_features, student_features):
        # Cosine similarity
        teacher_normalized = tf.nn.l2_normalize(teacher_features, axis=1)
        student_normalized = tf.nn.l2_normalize(student_features, axis=1)
        similarity_matrix = tf.matmul(teacher_normalized, student_normalized, transpose_b=True)
        return similarity_matrix

    def compute_afd_loss(self, similarity_matrix):
        # Mean squared error between similarity matrices
        afd_loss = tf.reduce_mean(tf.square(similarity_matrix))
        return afd_loss

# Ensure to use the Distiller class in your training and evaluation workflow as needed.
