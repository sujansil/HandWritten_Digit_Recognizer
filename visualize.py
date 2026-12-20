import tkinter as tk

def show_image(image, actual, predicted, probability):
    root = tk.Tk()
    root.title("Digit Recognizer")

    scale = 10
    canvas = tk.Canvas(root, width=280, height=280)
    canvas.pack()

    for i in range(28):
        for j in range(28):
            pixel = int(image[i * 28 + j] * 255)
            color = f"#{pixel:02x}{pixel:02x}{pixel:02x}"

            canvas.create_rectangle(
                j * scale, i * scale,
                (j + 1) * scale, (i + 1) * scale,
                fill=color, outline=""
            )

    tk.Label(root, text=f"Actual digit: {actual}").pack()
    tk.Label(root, text=f"Predicted digit: {predicted}").pack()
    tk.Label(root, text=f"Probability: {probability:.2%}").pack()

    root.mainloop()