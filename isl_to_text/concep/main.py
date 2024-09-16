def predict_isl_sign(model, keypoints, label_encoder):
    keypoints_tensor = torch.tensor(keypoints, dtype=torch.float32).unsqueeze(0)  # Add batch dimension
    with torch.no_grad():
        outputs = model(keypoints_tensor)
        _, predicted_class = torch.max(outputs, 1)
    return label_encoder.inverse_transform([predicted_class.item()])[0]

# Load the trained model and label encoder
def load_model():
    model = ISLModel(input_size, num_classes)  # Define model same as during training
    model.load_state_dict(torch.load('isl_model.pth'))
    model.eval()  # Set model to evaluation mode
    
    label_encoder = torch.load('label_encoder.pkl')  # Load label encoder
    return model, label_encoder

# Real-time prediction with webcam
def real_time_prediction():
    model, label_encoder = load_model()

    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        keypoints = extract_keypoints(frame)
        if len(keypoints) > 0:
            predicted_label = predict_isl_sign(model, keypoints, label_encoder)
            print(f'Predicted ISL Sign: {predicted_label}')

        # Display the frame
        cv2.imshow('ISL Real-Time Prediction', frame)
        
        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    real_time_prediction()
