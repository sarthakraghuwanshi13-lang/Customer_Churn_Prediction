cd backend
Write-Host "Installing dependencies..."
pip install -r requirements.txt

Write-Host "Training the model..."
python train_model.py

Write-Host "Starting the Flask API..."
Start-Process python -ArgumentList "app.py" -NoNewWindow

Write-Host "Opening the frontend..."
Start-Process "..\frontend\index.html"
