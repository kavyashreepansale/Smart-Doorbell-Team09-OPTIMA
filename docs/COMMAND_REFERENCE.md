# Windows PowerShell Command Reference

Run all commands in **Windows PowerShell** from:
`C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell`

| Task | PowerShell Command | What It Does |
|---|---|---|
| Open project folder | `cd "C:\Users\Kavya Panasale\Desktop\Smart_Doorbell_Final\Complete_Smart_Doorbell"` | Navigates to the integrated project root |
| Check Python & Git | `python --version; git --version` | Verifies Python and Git are installed |
| Install dependencies | `pip install -r requirements.txt` | Installs PyTorch, Streamlit, PySerial, ReportLab, etc. |
| Generate all JSON demos | `python -m hub.main --demo all` | Runs Battery, Audio, Gesture, Complete, and Board Check |
| Check ESP32 COM port | `[System.IO.Ports.SerialPort]::GetPortNames()` | Lists currently attached Windows COM ports |
| Run board check only | `python -m hub.board_check` | Probes serial ports and writes `results/board_check.json` |
| Run automated tests | `python -m pytest -v tests/test_hub.py` | Executes the 9-test `pytest` suite |
| Launch dashboard | `streamlit run hub/dashboard.py` | Starts the interactive web UI (`http://localhost:8501`) |
| Stop dashboard | Press `Ctrl + C` in PowerShell | Stops the Streamlit server |
