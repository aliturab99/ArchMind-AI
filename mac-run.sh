set -e

echo "Starting Model Training Pipeline..."

echo "Starting creating Env. and installing Packages"

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

echo "Starting Loading Data"

git clone -q --depth 1 https://github.com/m-agour/ResPlan
cd ResPlan && unzip -oq ResPlan.zip
cd ..

echo "Starting setting dataset for Training"

pip install -q shapely
python floorplan.py prep --pkl ResPlan/ResPlan.pkl --split ResPlan/split.json

echo "Training Model (adding 20k step as per test after 20k this start overfitting almost 96 epochs (100 batch size for each epoch) )"

mkdir floorplan
python floorplan.py train --steps 20000 --out /floorplan

echo "Checking is model is working"

python floorplan.py sample --out /floorplan --index 0 --rooms bedroom=3,bathroom=2,kitchen=1,living=1,balcony=1