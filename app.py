from flask import Flask, request, render_template, flash, session, send_file
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import matplotlib.pyplot as plt
import io
import numpy as np
from io import BytesIO
import base64
from sklearn.model_selection import train_test_split

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# Variabel global untuk data dan model
train_data = None
knn_model = None
test_data = None


def import_file_to_session(request, session_key):
    # Fungsi untuk mengimpor file CSV atau Excel dan menyimpannya ke session
    file = request.files['file']
    if file.filename.endswith('.csv'):
        df = pd.read_csv(file)  # Membaca file CSV
    elif file.filename.endswith('.xlsx'):
        df = pd.read_excel(file)  # Membaca file Excel
    else:
        flash("File harus berformat CSV atau Excel", "error")
        raise ValueError("File harus berformat CSV atau Excel")
    # Menyimpan dataframe ke session
    return df, df.shape


def plot_confusion_matrix(conf_matrix):
    # Fungsi untuk plot confusion matrix dan mengonversinya menjadi image untuk ditampilkan di HTML
    fig, ax = plt.subplots()
    ax.matshow(conf_matrix, cmap='Blues')
    for (i, j), z in np.ndenumerate(conf_matrix):
        ax.text(j, i, f'{z}', ha='center', va='center', color='red')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')

    # Simpan gambar sebagai base64 untuk digunakan di HTML
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    confusion_image_data = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return confusion_image_data


def plot_prediction_distribution(y_train, y_pred):
    # Fungsi untuk plot distribusi prediksi dan mengonversinya menjadi image
    plt.figure(figsize=(6, 4))
    plt.hist([y_train, y_pred], bins=10, label=['True', 'Predicted'])
    plt.legend(loc='best')
    plt.title('Prediction Distribution')

    # Simpan gambar sebagai base64 untuk digunakan di HTML
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    distribution_image_data = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()
    return distribution_image_data


def train_knn_model(X_train, y_train, k_value):
    # Fungsi untuk melatih model KNN
    knn = KNeighborsClassifier(n_neighbors=k_value)
    knn.fit(X_train, y_train)
    return knn


@app.route('/', methods=['GET', 'POST'])
def index():
    global train_data, knn_model  # Gunakan variabel global untuk data dan model
    df, shape, accuracy, precision, recall, f1, distribution_image_data, conf_matrix, confusion_image_data = None, None, None, None, None, None, None, None, None

    if request.method == 'POST' and 'file' in request.files:
        # Impor file CSV atau Excel dan simpan data
        try:
            df, shape = import_file_to_session(request, 'train_data')
            train_data = df  # Menyimpan dataframe ke session untuk digunakan di route ini
        except ValueError as e:
            flash(str(e), "error")
            return render_template('pages/index.html', df=df, shape=shape)

    if train_data is not None:
        df = train_data.head(10)  # Ambil sampel 10 data pertama
        shape = train_data.shape

    if request.method == 'POST' and 'file' in request.files:
        # Impor file CSV atau Excel dan simpan data
        try:
            df, shape = import_file_to_session(request, 'train_data')
            train_data = df  # Menyimpan dataframe ke session untuk digunakan di route ini
        except ValueError as e:
            flash(str(e), "error")
            return render_template('pages/index.html', df=df, shape=shape)

    if train_data is not None:
        df = train_data.head(10)  # Ambil sampel 10 data pertama
        shape = train_data.shape

    if request.method == 'POST' and 'x_columns' in request.form and 'y_column' in request.form and 'k_value' in request.form:
        if train_data is None:
            flash(
                "Data belum di-upload. Silakan upload file CSV terlebih dahulu.",
                "error")
            return render_template('pages/index.html', df=df, shape=shape)

        # Ambil input dari form
        x_columns = request.form.getlist('x_columns')
        y_column = request.form['y_column']
        k_value = int(request.form['k_value'])

        if not x_columns or not y_column:
            flash("Pilih fitur (X) dan target (Y) terlebih dahulu.", "error")
            return render_template('pages/index.html', df=df, shape=shape)

        # Validasi kolom yang dipilih ada di dataset
        if any(col not in train_data.columns
               for col in x_columns + [y_column]):
            flash("Kolom yang dipilih tidak ada dalam dataset.", "error")
            return render_template('pages/index.html', df=df, shape=shape)

        # Label Encoding untuk kolom kategori
        le = LabelEncoder()
        for column in x_columns + [y_column]:
            if train_data[column].dtype == 'object':
                le.fit(train_data[column].astype(str))
                train_data[column] = le.transform(
                    train_data[column].astype(str))

        # Pisahkan data menjadi train dan test
        X = train_data[x_columns]
        y = train_data[y_column]
        X_train, X_test, y_train, y_test = train_test_split(X,
                                                            y,
                                                            test_size=0.3,
                                                            random_state=42)

        # Latih model
        knn_model = train_knn_model(X_train, y_train, k_value)

        # Evaluasi model menggunakan data uji
        y_pred = knn_model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        conf_matrix = confusion_matrix(y_test, y_pred)

        if conf_matrix is not None:
            confusion_image_data = plot_confusion_matrix(conf_matrix)

        if y_test is not None and y_pred is not None:
            distribution_image_data = plot_prediction_distribution(
                y_test, y_pred)

    return render_template(
        'pages/index.html',
        df=df,
        shape=shape,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        conf_matrix=conf_matrix,
        confusion_image_data=confusion_image_data,
        distribution_image_data=distribution_image_data,
    )


@app.route('/testing', methods=['GET', 'POST'])
def testing():
    global test_data, knn_model, train_data
    df = None
    shape = None
    result_data = None

    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            test_data = pd.read_csv(file)

            if test_data.empty:
                flash(
                    "File CSV tidak memiliki data. Harap unggah file yang valid.",
                    "error")
                return render_template('pages/testing.html',
                                       df=df,
                                       shape=shape,
                                       result_data=result_data)

            if train_data is None:
                flash(
                    "Data latih belum diunggah. Harap unggah data latih terlebih dahulu.",
                    "error")
                return render_template('pages/testing.html',
                                       df=df,
                                       shape=shape,
                                       result_data=result_data)

            # Display first 10 rows of the test data
            df = test_data.head(10)
            shape = test_data.shape  # Store the full shape for later

            # Perform Label Encoding on categorical features
            le = LabelEncoder()
            for column in test_data.select_dtypes(include=['object']).columns:
                test_data[column] = le.fit_transform(test_data[column])

        # Handling prediction when the "predict" button is clicked
        if 'predict' in request.form:
            try:
                if knn_model is None:
                    flash(
                        "Model KNN belum dilatih. Harap latih model terlebih dahulu.",
                        "error")
                    return render_template('pages/testing.html',
                                           df=df,
                                           shape=shape,
                                           result_data=result_data)

                # Prediction with KNN model
                predictions = knn_model.predict(test_data)
                test_data['keterangan'] = predictions
                test_data['keterangan'] = test_data['keterangan'].map({
                    0:
                    'tepat waktu',
                    1:
                    'terlambat'
                })
                session['result_data'] = test_data.to_json(
                )  # Save prediction results in session
                result_data = test_data  # Store the full result data
            except Exception as e:
                flash(f"Terjadi kesalahan saat melakukan prediksi: {str(e)}",
                      "error")
                return render_template('pages/testing.html',
                                       df=df,
                                       shape=shape,
                                       result_data=result_data)

    return render_template(
        'pages/testing.html',
        df=df,  # Display only the first 10 rows
        shape=shape,  # Shape of the full dataset
        result_data=result_data,  # Full result data with predictions
    )


@app.route('/download', methods=['GET'])
def download_excel():
    if 'result_data' in session:
        # Ambil data hasil prediksi dari session
        result_data = pd.read_json(session['result_data'])

        # Simpan data ke dalam file Excel di memori
        output = BytesIO()
        with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
            result_data.to_excel(writer,
                                 index=False,
                                 sheet_name='Hasil Prediksi')
        output.seek(0)

        # Kirim file Excel sebagai respon
        return send_file(
            output,
            as_attachment=True,
            download_name='hasil_prediksi.xlsx',
            mimetype=
            'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
    else:
        return "Data tidak tersedia untuk diunduh.", 400


@app.route('/prediksi', methods=['GET', 'POST'])
def prediksi():
    global knn_model
    prediction = None
    if request.method == 'POST':
        try:
            nim = request.form['nim']
            jenis_kelamin = request.form['jenis_kelamin']
            umur = int(request.form['umur'])

            jenis_kelamin = 0 if jenis_kelamin == 'Laki-laki' else 1

            # Ambil status dan IPS secara terpisah dan konversikan IPS ke float
            status_1 = 0 if request.form['status1'] == 'Aktif' else 1
            ips_1 = float(request.form['ips1'])
            status_2 = 0 if request.form['status2'] == 'Aktif' else 1
            ips_2 = float(request.form['ips2'])
            status_3 = 0 if request.form['status3'] == 'Aktif' else 1
            ips_3 = float(request.form['ips3'])
            status_4 = 0 if request.form['status4'] == 'Aktif' else 1
            ips_4 = float(request.form['ips4'])
            status_5 = 0 if request.form['status5'] == 'Aktif' else 1
            ips_5 = float(request.form['ips5'])
            status_6 = 0 if request.form['status6'] == 'Aktif' else 1
            ips_6 = float(request.form['ips6'])

            ipk = float(request.form['ipk'])
            sks_kumulatif = int(request.form['sks_kumulatif'])

            # Siapkan data untuk prediksi
            data_input = [[
                jenis_kelamin, umur, status_1, ips_1, status_2, ips_2,
                status_3, ips_3, status_4, ips_4, status_5, ips_5, status_6,
                ips_6, ipk, sks_kumulatif
            ]]

            data_input = pd.DataFrame(data_input)

            # Pastikan model KNN ada sebelum digunakan

            if knn_model:
                # Menggunakan model KNN yang sudah dilatih untuk memprediksi
                prediction = knn_model.predict(data_input)

                # Mapping hasil prediksi ke kategori
                mapping = {0: "Tepat Waktu", 1: "Terlambat"}
                prediction = mapping.get(prediction[0], "Hasil tidak dikenali")

            else:
                prediction = "Model KNN tidak tersedia. Harap pastikan model diload dengan benar."

        except Exception as e:
            prediction = f"Terjadi kesalahan saat memproses data. Pastikan semua input valid. Error: {e}"

    return render_template('pages/prediksi.html', prediction=prediction)


if __name__ == '__main__':
    app.run(debug=True)
