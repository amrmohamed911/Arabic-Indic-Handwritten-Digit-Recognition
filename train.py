"""Train on the mixed data. Only validation loss is used to select weights."""
from pathlib import Path
import json
import time
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers as L

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'


def custom_cnn():
    # The convolution filters start from random weights.
    model = keras.Sequential([keras.Input((28, 28, 1)),
                              L.RandomRotation(0.023, fill_mode='constant'),
                              L.RandomTranslation(.06, .06, fill_mode='constant')])
    for filters in (24, 48, 80):
        model.add(L.Conv2D(filters, 3, padding='same', use_bias=False))
        model.add(L.BatchNormalization())
        model.add(L.ReLU())
        model.add(L.MaxPooling2D())
    model.add(L.Flatten())
    model.add(L.Dense(96, activation='relu'))
    model.add(L.Dropout(.30))
    model.add(L.Dense(10, activation='softmax'))
    return model


def fit(model, rate, epochs, x, y, validation):
    model.compile(optimizer=keras.optimizers.Adam(rate),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    callbacks = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True),
                 keras.callbacks.ReduceLROnPlateau(factor=.4, patience=1, min_lr=1e-5)]
    history = model.fit(x, y, batch_size=192, epochs=epochs, validation_data=validation,
                        callbacks=callbacks, verbose=2)
    return history.history


def training_data():
    with np.load(ROOT/'combined.npz') as data:
        x, y = data['train_x'], data['train_y']
        team = np.flatnonzero(data['train_page'])
        # Give the small handwriting collection more exposure during training only.
        order = np.concatenate([np.arange(len(y)), np.tile(team, 5)])
        x, y = x[order, ..., None].astype('float32') / 255, y[order]
        valid = data['validation_x'][..., None].astype('float32') / 255, data['validation_y']
    return x, y, valid


def mobilenet(pretrained=False):
    # Grayscale [0,1] -> 48 x 48 RGB [-1,1] as expected by MobileNetV2.
    image = keras.Input((28, 28, 1))
    x = L.Resizing(48, 48)(image)
    x = L.Concatenate()([x, x, x])
    x = L.Rescaling(2, offset=-1)(x)
    weights = str(MODELS/'imagenet.h5') if pretrained else None
    base = keras.applications.MobileNetV2(input_shape=(48,48,3), include_top=False, weights=weights)
    # The first blocks stay fixed. Compute their outputs just once per image.
    cut = base.get_layer('block_12_add').output
    early = keras.Model(base.input, cut, name='early_blocks')
    early.trainable = False
    encoder = keras.Model(image, early(x, training=False), name='encoder')
    late = keras.Model(cut, base.output, name='last_blocks')
    head = keras.Sequential([late, L.GlobalAveragePooling2D(), L.Dropout(.25),
                             L.Dense(10, activation='softmax')], name='classifier')
    return keras.Sequential([encoder, head]), encoder, head


def transfer(x, y, valid):
    model, encoder, head = mobilenet(pretrained=True)
    features = encoder.predict(x, batch_size=192, verbose=2)
    validation = encoder.predict(valid[0], batch_size=192, verbose=2), valid[1]
    # Start with the new output layer. Then adapt the last blocks as well.
    head.layers[0].trainable = False
    first = fit(head, .002, 2, features, y, validation)
    initial = head.get_weights()
    head.layers[0].trainable = True
    second = fit(head, .0004, 5, features, y, validation)
    if min(first['val_loss']) < min(second['val_loss']):
        head.set_weights(initial)
    return model, {key: first[key]+second[key] for key in first}


def train(name):
    keras.utils.set_random_seed(42)
    x, y, valid = training_data()
    start = time.perf_counter()
    if name == 'cnn':
        model = custom_cnn()
        history = fit(model, .0015, 10, x, y, valid)
    else:
        model, history = transfer(x, y, valid)
    seconds = time.perf_counter() - start
    MODELS.mkdir(exist_ok=True)
    # Save inference weights only, so the app does not load the optimizer.
    plain = custom_cnn() if name == 'cnn' else mobilenet()[0]
    plain.set_weights(model.get_weights())
    plain.save_weights(MODELS/f'{name}.weights.h5')
    record = {'seconds':round(seconds, 2), 'parameters':model.count_params(), 'history':history}
    (MODELS/f'{name}.json').write_text(json.dumps(record, indent=2))
    print(name, 'training seconds', round(seconds, 1), flush=True)


def load_model(name):
    model = custom_cnn() if name == 'cnn' else mobilenet()[0]
    model.load_weights(MODELS/f'{name}.weights.h5')
    return model


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or ['cnn', 'transfer']:
        if name not in ('cnn', 'transfer'):
            raise SystemExit('Choose cnn or transfer, or run without arguments for both.')
        train(name)
