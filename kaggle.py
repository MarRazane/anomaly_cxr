# 1. Install the Kaggle CLI
pip install kaggle

# 2. Get your API token:
#    kaggle.com → click your avatar → Settings → API → "Create New Token"
#    This downloads kaggle.json

# 3. Put the token in the right place
# Linux / macOS:
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
# Windows: move kaggle.json to C:\Users\<YourUser>\.kaggle\kaggle.json

# 4. Download the notebook output into a local folder
kaggle kernels output razanemarref07/notebook89c6ee59f7 -p ./notebook_output