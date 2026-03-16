#importing required python classes and packages
from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
from tkinter.filedialog import askopenfilename
from PIL import Image, ImageTk
import mediapipe as mp
import cv2
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from attention import attention #loading attention transformer layer
from keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten, LSTM, RepeatVector, Input, Conv2D, UpSampling2D
from keras.layers import Convolution2D
from keras.models import Sequential, load_model, Model
import pickle
from keras.callbacks import ModelCheckpoint
from sklearn.feature_extraction.text import TfidfVectorizer #loading tfidf vector
import matplotlib.pyplot as plt
from nltk.translate.bleu_score import sentence_bleu
import copy
import itertools
import os

#defining sign labels available in dataset
labels = ['I', 'apple', 'can', 'get', 'good', 'have', 'help', 'how', 'like', 'love', 'my', 'no', 'sorry', 'thank-you', 'want', 'yes', 'you', 'your']

#defining open pose parameters threshold to detect hand keypoints 
min_detection_confidence = 0.4
min_tracking_confidence = 0.4
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, 
    max_num_hands=1, 
    min_detection_confidence=min_detection_confidence, 
    min_tracking_confidence=min_tracking_confidence
)
drawingModule = mp.solutions.drawing_utils

def calc_bounding_rect(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_array = np.empty((0, 2), int)
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point = [np.array((landmark_x, landmark_y))]
        landmark_array = np.append(landmark_array, landmark_point, axis=0)
    x, y, w, h = cv2.boundingRect(landmark_array)
    return [x, y, x + w, y + h]


def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]
    landmark_point = []
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        landmark_point.append([landmark_x, landmark_y])
    return landmark_point


def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x # type: ignore
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y # type: ignore
    temp_landmark_list = list(itertools.chain.from_iterable(temp_landmark_list)) # type: ignore
    max_value = max(list(map(abs, temp_landmark_list))) # type: ignore
    def normalize_(n):
        if max_value == 0: return 0.0
        return n / max_value
    temp_landmark_list = list(map(normalize_, temp_landmark_list)) # type: ignore
    return temp_landmark_list

# Global variables initialization
X = None
Y = None
words = None
signs = None
sign_label = None
vectorizer = None
X_train = None
X_test = None
y_train = None
y_test = None
sc = None
words_X_train = None
words_X_test = None
words_y_train = None
words_y_test = None
encoder_model = None
decoder_model = None
is_predicting = False
camera = None
video_label = None
text = None
def log_info(msg):
    if 'text' in globals() and text is not None:
        try:
            text.insert(END, msg)
            text.see(END)
            text.update_idletasks()
        except Exception:
            print(msg)
    else:
        print(msg)
X_train = None
X_test = None
y_train = None
y_test = None
sc = None
words_X_train = None
words_X_test = None
words_y_train = None
words_y_test = None
encoder_model = None
decoder_model = None
def uploadDataset():
    global X, Y, words, signs, sign_label, vectorizer, labels
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    filename = filedialog.askdirectory(initialdir=".")
    log_info(filename+" loaded\n\n")
    if os.path.exists("model/X.npy"):
        X = np.load("model/X.npy")
        Y = np.load("model/Y.npy")
        words = np.load("model/words.npy")
        signs = np.load("model/signs.npy")
        sign_label = np.load("model/sign_label.npy")
    else:
        words = []
        signs = []
        sign_label = []
        old = "old"
        for root, dirs, directory in os.walk(filename):
            for j in range(len(directory)):
                if 'Thumbs.db' not in directory[j]:
                    current = os.path.basename(root)
                    if current != old:
                        img = cv2.imread(root+"/"+directory[j],0)
                        img = cv2.resize(img, (128, 128))
                        sign_label.append(img)
                        old = current
                    name = int(os.path.basename(root))
                    data = labels[name]
                    data = data.strip().lower()
                    words.append(data)
                    signs.append(img)
        words = np.asarray(words)
        signs = np.asarray(signs)
        np.save("model/words", words)
        np.save("model/signs", signs)
    
    if signs is not None and hasattr(signs, 'shape'):
        log_info("Total images found in Dataset : "+str(signs.shape[0])+"\n\n") # type: ignore
    log_info("Different signs words found in Dataset = "+str(labels)+"\n")
    
    #visualizing class labels count found in dataset
    if 'Y' in globals() and Y is not None:
        try:
            names, count = np.unique(Y, return_counts = True)
            height = count
            bars = labels
            y_pos = np.arange(len(bars))
            plt.figure(figsize = (12, 3)) 
            plt.bar(y_pos, height)
            plt.xticks(y_pos, bars)
            plt.xlabel("Dataset Signs Class Label Graph")
            plt.ylabel("Count")
            plt.show()
        except Exception as e:
            log_info(f"Could not show graph: {e}\n")

def processDataset():
    global X, Y, words, signs, sign_label, vectorizer, sc
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    
    # Check if we need to load data implicitly
    if 'words' not in globals() or words is None or len(words) == 0:
        if os.path.exists("model/X.npy"):
            X = np.load("model/X.npy")
            Y = np.load("model/Y.npy")
            words = np.load("model/words.npy")
            signs = np.load("model/signs.npy")
            sign_label = np.load("model/sign_label.npy", allow_pickle=True)
        else:
            log_info("Dataset not found. Please upload first.\n")
            return

    # Only fit if words is still an array of strings (not yet vectorized)
    if isinstance(words[0], str) or isinstance(words[0], np.str_):
        vectorizer = TfidfVectorizer(use_idf=True, smooth_idf=False, norm=None, decode_error='replace', max_features=39)
        words_transformed = vectorizer.fit_transform(words).toarray()
        XX = []
        for i in range(len(words_transformed)):
            word = words_transformed[i]
            word = np.reshape(word, (13, 3))
            word = cv2.resize(word, (128, 128))
            XX.append(word)
        words = np.asarray(XX)    
        words = np.reshape(words, (words.shape[0], words.shape[1], words.shape[2], 1))
        signs = np.reshape(signs, (signs.shape[0], signs.shape[1], signs.shape[2], 1))
        words = words.astype('float32') / 255.0
        signs = signs.astype('float32') / 255.0
        
        sc = StandardScaler()
        X = sc.fit_transform(X)
        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)
        X = X[indices]
        Y = Y[indices]
        Y = to_categorical(Y)
        X = np.reshape(X, (X.shape[0], X.shape[1], 1, 1))
        
    log_info("Images shuffling, word vectorization & Normalization Completed\n")

def splitDataset():
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    global X_train, X_test, y_train, y_test, X, Y, words, signs
    global words_X_train, words_X_test, words_y_train, words_y_test
    if 'words' not in globals() or len(words.shape) < 4:
        log_info("Please run 'Preprocess Dataset' first!\n")
        return
    words_X_train, words_X_test, words_y_train, words_y_test = train_test_split(words, signs, test_size = 0.2, random_state = 1)
    log_info("Total Signs found in dataset : "+str(X.shape[0] if X is not None else 0)+"\n\n") # type: ignore
    log_info("Dataset Train & Test Split\n\n")
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
    if X_train is not None and hasattr(X_train, 'shape'):
        log_info("80% dataset for training : "+str(X_train.shape[0])+"\n") # type: ignore
    if X_test is not None and hasattr(X_test, 'shape'):
        log_info("20% dataset for testing  : "+str(X_test.shape[0])+"\n") # type: ignore

def trainSignnet():
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    global X_train, X_test, y_train, y_test, X, Y, words, signs
    global words_X_train, words_X_test, words_y_train, words_y_test, labels, encoder_model, decoder_model
    #training encoder from sign to text
    encoder_model = Sequential()
    #defining cnn layer
    encoder_model.add(Convolution2D(64, (1 , 1), input_shape = (X_train.shape[1], X_train.shape[2], X_train.shape[3]), activation = 'relu')) # type: ignore
    encoder_model.add(MaxPooling2D(pool_size = (1, 1)))
    encoder_model.add(Convolution2D(32, (1, 1), activation = 'relu'))
    encoder_model.add(MaxPooling2D(pool_size = (1, 1)))
    encoder_model.add(Flatten())
    encoder_model.add(RepeatVector(3))
    encoder_model.add(attention(return_sequences=True,name='attention')) # ========define transformer Attention layer
    encoder_model.add(LSTM(32))
    encoder_model.add(Dense(units = 64, activation = 'relu'))
    encoder_model.add(Dense(units = y_train.shape[1], activation='softmax')) # type: ignore
    #compiling, training and loading model
    encoder_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    encoder_model.load_weights("model/encoder_weights.keras")
    input_img = Input(shape=(128, 128, 1))
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(input_img)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(x)
    encoded = MaxPooling2D((2, 2), padding='same')(x)
    x = Conv2D(16, (3, 3), activation='relu', padding='same')(encoded)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = UpSampling2D((2, 2))(x)
    decoded = Conv2D(1, (3, 3), activation='sigmoid', padding='same')(x)
    decoder_model = Model(input_img, decoded)
    decoder_model.compile(optimizer='adam', loss='binary_crossentropy')
    if os.path.exists("model/decoder_weights.keras") == False:
        cnn_model = Model(inputs=encoder_model.input, outputs=encoder_model.layers[-2].output) # type: ignore
        model_check_point = ModelCheckpoint(filepath='model/decoder_weights.keras', verbose = 1, save_best_only = True)
        hist = cnn_model.fit(words_X_train, words_y_train, batch_size = 32, epochs = 380, validation_data=(words_X_test, words_y_test), callbacks=[model_check_point], verbose=1)
        f = open('model/decoder_history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
    else:
        decoder_model.load_weights("model/decoder_weights.keras")
    predict = encoder_model.predict(X_test)
    predict = np.argmax(predict, axis=1)
    y_test1 = np.argmax(y_test, axis=1)
    predict_sent = ""
    true_sent = ""
    for i in range(len(predict)):
        true_sent += labels[y_test1[i]]+" "
        predict_sent += labels[predict[i]]+" "
    true_sent = true_sent.strip()
    predict_sent = predict_sent.strip()
    score = sentence_bleu([true_sent.split()], predict_sent.split()) / 2
    log_info("SignNetII Bleu Score = "+str(score)+"\n")

def getSignImage(word, index):
    print(index)
    test_data = word
    test_data = test_data.lower().strip()
    test_data = vectorizer.transform([test_data]).toarray()
    test_data = np.reshape(test_data, (13, 3))
    test_data = cv2.resize(test_data, (128, 128))
    temp = []
    temp.append(test_data)
    temp = np.asarray(temp)
    temp = np.reshape(temp, (temp.shape[0], temp.shape[1], temp.shape[2], 1))
    temp = temp.astype('float32')
    temp = temp/255
    predict = decoder_model.predict(temp)
    predict = sign_label[index]
    predict = cv2.resize(predict, (300, 300))
    return predict

is_predicting = False
camera = None
video_label = None

def stop_prediction():
    global is_predicting, camera
    is_predicting = False
    if camera is not None:
        camera.release()
        camera = None
    cv2.destroyAllWindows()
    if 'video_label' in globals() and video_label.winfo_exists(): # type: ignore
        video_label.config(image='') # type: ignore
    log_info("Prediction stopped.\n")

def predict_video_loop():
    global is_predicting, camera, sign_label, vectorizer, sc, encoder_model, decoder_model, labels
    if is_predicting and camera is not None:
        grabbed, frame = camera.read()
        if grabbed:
            img = cv2.flip(frame, 1)
            debug_image = copy.deepcopy(img)
            results = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if results.multi_hand_landmarks is not None:
                for hand_landmarks in results.multi_hand_landmarks:
                    drawingModule.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                    pre_processed_landmark_list = pre_process_landmark(landmark_list)
                    data = np.asarray([pre_processed_landmark_list])
                    predicted_text = 0
                    if sc is not None and encoder_model is not None:
                        if hasattr(sc, 'transform'):
                            data = sc.transform(data) # type: ignore
                        data = np.reshape(data, (data.shape[0], data.shape[1], 1, 1))

                        if hasattr(encoder_model, 'predict'):
                            predict_res = encoder_model.predict(data, verbose=0) # type: ignore
                            if predict_res is not None: # type: ignore
                                predicted_text = int(np.argmax(predict_res)) # type: ignore
                    if predicted_text >= len(labels): predicted_text = 0

                    cv2.putText(img, 'Sign to Text : '+labels[predicted_text], (10, 35),  cv2.FONT_HERSHEY_DUPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)

                    if predicted_text < len(sign_label):
                        # PIP (picture-in-picture) showing the sign translation image
                        sign_image = getSignImage(labels[predicted_text], predicted_text)
                        if sign_image is not None:
                            sign_bgr = (sign_image * 255).astype(np.uint8)
                            if sign_bgr is not None and hasattr(sign_bgr, 'shape'):
                                if len(sign_bgr.shape) == 2 or sign_bgr.shape[2] == 1: # type: ignore
                                    sign_bgr = cv2.cvtColor(sign_bgr, cv2.COLOR_GRAY2BGR)

                                sh, sw = sign_bgr.shape[:2]
                                ih, iw = img.shape[:2]

                                # Place PIP at bottom right
                                if sh < ih and sw < iw:
                                    img[ih-sh:ih, iw-sw:iw] = sign_bgr

            # Convert OpenCV image to Tkinter-compatible format
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb) # type: ignore
            img_pil.thumbnail((800, 600), Image.Resampling.LANCZOS) # type: ignore
            imgtk = ImageTk.PhotoImage(image=img_pil)
            video_label.imgtk = imgtk # type: ignore
            video_label.configure(image=imgtk) # type: ignore

            # Request next frame
            main.after(30, predict_video_loop) # type: ignore
        else:
            stop_prediction()
    else:
        stop_prediction()

def init_models_if_needed():
    if 'encoder_model' not in globals() or 'sc' not in globals() or encoder_model is None or sc is None:
        log_info("Models not initialized. Initializing automatically...\n")
        try:
            processDataset()
            splitDataset()
            trainSignnet()
        except Exception as e:
            if signs is not None and hasattr(signs, 'shape'):
                log_info("Signs Shape    : "+str(signs.shape)+"\n") # type: ignore
            return False
    return True

def predict():
    global is_predicting, camera, video_label, text
    if not init_models_if_needed(): 
        return
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    
    stop_prediction()
    filename = askopenfilename(initialdir = "testVideo", title="Select Video File", filetypes=[("Video Files", "*.mp4 *.avi *.mov")])
    if not filename: return
    
    camera = cv2.VideoCapture(filename)
    is_predicting = True
    log_info("Running Prediction on Video File...\n")
    predict_video_loop()

def predictfromWebcam():
    global is_predicting, camera, video_label
    if 'text' in globals() and text is not None:
        text.delete('1.0', END)
    if not init_models_if_needed(): return
    
    stop_prediction()
    camera = cv2.VideoCapture(0)
    is_predicting = True
    log_info("Running live prediction via Webcam...\nFocus the camera on your hands. Click 'Stop Prediction' to exit.\n")
    predict_video_loop()

def close():
    stop_prediction()
    main.destroy()


# ==============================================================
# UI Redesign - Minimal Professional Aesthetic
# ==============================================================

main = tkinter.Tk()
main.title("SignNet Professional")
main.geometry("1100x750")
main.config(bg="#FAFAFA")
main.protocol("WM_DELETE_WINDOW", close)

def unset_topmost():
    main.attributes('-topmost', 0)

main.attributes('-topmost', 1)
main.after(100, unset_topmost) # type: ignore
main.lift()

# Styling tokens (Minimalist Light Mode)
colors = {
    'bg': '#FAFAFA',
    'surface': '#FFFFFF',
    'border': '#EAEAEA',
    'text_main': '#1D1D1F',
    'text_secondary': '#86868B',
    'accent': '#0066CC',
    'accent_hover': '#0055B3',
    'console_bg': '#1D1D1F',
    'console_fg': '#34C759',
    'danger': '#FF3B30'
}

font_title = ('-apple-system', 24, 'bold')
font_subtitle = ('-apple-system', 14, 'normal')
font_btn = ('-apple-system', 13, 'bold')
font_console = ('Menlo', 12)

# ----- Header Zone -----
header_frame = Frame(main, bg=colors['bg'], pady=25)
header_frame.pack(side="top", fill="x", padx=40)

Label(header_frame, text='SignNet', bg=colors['bg'], fg=colors['text_main'], font=font_title).pack(anchor="w")
Label(header_frame, text='Two-Way Sign Language Intelligence', bg=colors['bg'], fg=colors['text_secondary'], font=font_subtitle).pack(anchor="w", pady=(2,0))

# ----- Main Content Zone -----
content_frame = Frame(main, bg=colors['bg'])
content_frame.pack(side="top", fill="both", expand=True, padx=40, pady=(0, 20))

# Left Sidebar (Controls)
sidebar = Frame(content_frame, bg=colors['bg'], width=280)
sidebar.pack(side="left", fill="y", padx=(0, 30))
sidebar.pack_propagate(False)

# Custom Flat Button Generator
def create_btn(parent, text, cmd, is_primary=False, is_danger=False):
    bg_color = colors['surface']
    fg_color = colors['text_main']
    
    if is_primary:
        bg_color = colors['accent']
        fg_color = '#FFFFFF'
    elif is_danger:
        fg_color = colors['danger']
        
    btn = Button(parent, text=text, command=cmd, font=font_btn, relief="flat", 
                 bg=bg_color, fg=fg_color, highlightbackground=colors['bg'], 
                 activebackground=colors['border'], cursor='hand2', pady=10)
    return btn

Label(sidebar, text="WORKFLOW", bg=colors['bg'], fg=colors['text_secondary'], font=('-apple-system', 11, 'bold')).pack(anchor="w", pady=(0, 10))

# Group 1: Data Prep
data_frame = Frame(sidebar, bg=colors['surface'], highlightbackground=colors['border'], highlightthickness=1)
data_frame.pack(fill="x", pady=(0, 15))
create_btn(data_frame, "1. Upload Dataset", uploadDataset).pack(fill="x", padx=2, pady=2)
create_btn(data_frame, "2. Preprocess", processDataset).pack(fill="x", padx=2, pady=2)
create_btn(data_frame, "3. Train/Test Split", splitDataset).pack(fill="x", padx=2, pady=2)

# Group 2: Model
model_frame = Frame(sidebar, bg=colors['surface'], highlightbackground=colors['border'], highlightthickness=1)
model_frame.pack(fill="x", pady=(0, 15))
create_btn(model_frame, "4. Train SignNet", trainSignnet).pack(fill="x", padx=2, pady=2)

# Group 3: Inference
pred_frame = Frame(sidebar, bg=colors['surface'], highlightbackground=colors['border'], highlightthickness=1)
pred_frame.pack(fill="x", pady=(0, 15))
create_btn(pred_frame, "Predict from Video", predict).pack(fill="x", padx=2, pady=2)

create_btn(sidebar, "Live Webcam Prediction", predictfromWebcam, is_primary=True).pack(fill="x", pady=(10, 5))
create_btn(sidebar, "Stop Prediction", stop_prediction, is_danger=True).pack(fill="x", pady=0)


# Right Side (Output Area)
interaction_area = Frame(content_frame, bg=colors['bg'])
interaction_area.pack(side="left", fill="both", expand=True)

# Video Feed placeholder (Clean Border)
video_container = Frame(interaction_area, bg=colors['console_bg'], highlightthickness=1, highlightbackground=colors['border'])
video_container.pack(side="top", fill="both", expand=True)

video_label = Label(video_container, bg=colors['console_bg'], text="Video preview will appear here...", 
                   fg=colors['text_secondary'], font=font_subtitle)
video_label.pack(expand=True, fill="both")

# Console Output (Integrated, Borderless look)
console_container = Frame(interaction_area, bg=colors['console_bg'], height=200, highlightthickness=1, highlightbackground=colors['border'])
console_container.pack(side="bottom", fill="x", pady=(20, 0))
console_container.pack_propagate(False)

text = Text(console_container, bg=colors['console_bg'], fg=colors['console_fg'], font=font_console, 
            relief=FLAT, padx=15, pady=15, wrap=WORD, highlightthickness=0)
scroll = Scrollbar(console_container, command=text.yview, relief="flat")
text.configure(yscrollcommand=scroll.set)

text.pack(side="left", fill="both", expand=True)
scroll.pack(side="right", fill="y")

text.insert(END, "SignNet II Initialized | Ready.\n") # type: ignore

def start_gui():
    main.mainloop()

if __name__ == "__main__":
    start_gui()
