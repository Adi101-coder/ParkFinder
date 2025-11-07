import numpy as np
import os
from tensorflow.keras import applications
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import optimizers
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dropout, Flatten, Dense

# Parameters
img_width, img_height = 48, 48
train_data_dir = 'train_data/train'
validation_data_dir = 'train_data/test'
batch_size = 32
epochs = 10
num_classes = 2

# Count files
files_train = 0
files_validation = 0

for sub_folder in os.listdir(train_data_dir):
    path = os.path.join(train_data_dir, sub_folder)
    if os.path.isdir(path):
        files_train += len(os.listdir(path))

for sub_folder in os.listdir(validation_data_dir):
    path = os.path.join(validation_data_dir, sub_folder)
    if os.path.isdir(path):
        files_validation += len(os.listdir(path))

print(f"Training samples: {files_train}, Validation samples: {files_validation}")

# Build model on top of VGG16
model = applications.VGG16(weights='imagenet', include_top=False, input_shape=(img_width, img_height, 3))

# Freeze first 10 layers
for layer in model.layers[:10]:
    layer.trainable = False

# Add custom layers
x = model.output
x = Flatten()(x)
predictions = Dense(num_classes, activation='softmax')(x)
model_final = Model(inputs=model.input, outputs=predictions)

# Compile model
model_final.compile(
    loss='categorical_crossentropy',
    optimizer=optimizers.SGD(learning_rate=0.0001, momentum=0.9),
    metrics=['accuracy']
)

# Data augmentation
train_datagen = ImageDataGenerator(
    rescale=1.0/255,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1.0/255)

# Load data
train_generator = train_datagen.flow_from_directory(
    train_data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

validation_generator = test_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(img_height, img_width),
    batch_size=batch_size,
    class_mode='categorical'
)

# Train model
print("Starting training...")
history = model_final.fit(
    train_generator,
    steps_per_epoch=files_train // batch_size,
    epochs=epochs,
    validation_data=validation_generator,
    validation_steps=files_validation // batch_size
)

# Save model
model_final.save('model_final.h5')
print("Model saved as model_final.h5")
