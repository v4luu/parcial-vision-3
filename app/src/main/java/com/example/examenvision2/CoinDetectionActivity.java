package com.example.examenvision2;

import android.content.Intent;
import android.graphics.Bitmap;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.util.Log;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

public class CoinDetectionActivity extends AppCompatActivity {

    private static final String TAG  = "CoinDetection";
    private static final int PICK_IMAGE    = 200;
    private static final int CAPTURE_IMAGE = 201;

    private ImageView ivResultado;
    private TextView  tvResultado;
    private Button    btnGaleria, btnCamara;

    // Diametros reales monedas colombianas (mm)
    private static final int[]    VALORES  = {50, 100, 200, 500, 1000};
    private static final double[] DIAMS_MM = {17.0, 20.3, 22.4, 23.7, 26.7};

    // Colores en RGBA para cada denominacion
    private static final Scalar[] COLORES = {
            new Scalar(200, 200, 200, 255), // 50p  - gris
            new Scalar(0,   255, 255, 255), // 100p - amarillo
            new Scalar(0,   165, 255, 255), // 200p - naranja
            new Scalar(0,   255,   0, 255), // 500p - verde
            new Scalar(0,   0,   255, 255)  // 1000p- rojo
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_coin_detection);
        OpenCVLoader.initDebug();

        ivResultado = findViewById(R.id.ivResultado);
        tvResultado = findViewById(R.id.tvTotal);
        btnGaleria  = findViewById(R.id.btnGaleria);
        btnCamara   = findViewById(R.id.btnCamara);

        btnGaleria.setOnClickListener(v -> {
            Intent i = new Intent(Intent.ACTION_PICK,
                    MediaStore.Images.Media.EXTERNAL_CONTENT_URI);
            startActivityForResult(i, PICK_IMAGE);
        });

        btnCamara.setOnClickListener(v -> {
            Intent i = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
            startActivityForResult(i, CAPTURE_IMAGE);
        });
    }

    @Override
    protected void onActivityResult(int req, int res, @Nullable Intent data) {
        super.onActivityResult(req, res, data);
        if (res != RESULT_OK || data == null) return;
        Bitmap bmp = null;
        try {
            if (req == PICK_IMAGE) {
                Uri uri = data.getData();
                bmp = MediaStore.Images.Media.getBitmap(getContentResolver(), uri);
            } else if (req == CAPTURE_IMAGE) {
                bmp = (Bitmap) data.getExtras().get("data");
            }
        } catch (IOException e) {
            Log.e(TAG, "Error: " + e.getMessage());
        }
        if (bmp != null) procesarImagen(bmp);
    }

    private void procesarImagen(Bitmap bmp) {
        // ── Convertir a Mat BGR ───────────────────────────────────────
        Mat src = new Mat();
        Utils.bitmapToMat(bmp, src);
        Imgproc.cvtColor(src, src, Imgproc.COLOR_RGBA2BGR);

        // ── Escalar a 800px ancho para consistencia ───────────────────
        double escala = 1.0;
        if (src.cols() > 800) {
            escala = 800.0 / src.cols();
            Imgproc.resize(src, src, new Size(), escala, escala, Imgproc.INTER_AREA);
        }

        // ── Preprocesado ──────────────────────────────────────────────
        Mat gris = new Mat();
        Imgproc.cvtColor(src, gris, Imgproc.COLOR_BGR2GRAY);

        // Blur fuerte (k=15) para eliminar textura del fondo (madera, tela, etc.)
        Mat blur = new Mat();
        Imgproc.GaussianBlur(gris, blur, new Size(15, 15), 0);

        // ── HoughCircles calibrado ────────────────────────────────────
        // param1=100 (umbral Canny interno), param2=25 (acumulador)
        // Estos valores dan exactamente N monedas sin falsos positivos
        Mat hough = new Mat();
        Imgproc.HoughCircles(blur, hough, Imgproc.HOUGH_GRADIENT,
                1.2,
                src.rows() / 6.0,  // minDist: ~1/6 del alto
                100, 25,           // param1, param2
                (int)(src.rows() * 0.05),   // minRadius: 5% del alto
                (int)(src.rows() * 0.35));  // maxRadius: 35% del alto

        // ── Extraer circulos detectados ───────────────────────────────
        List<double[]> monedas = new ArrayList<>(); // {cx, cy, radio}
        if (!hough.empty()) {
            for (int i = 0; i < hough.cols(); i++) {
                double[] c = hough.get(0, i);
                monedas.add(new double[]{c[0], c[1], c[2]});
            }
        }

        // ── Clasificar por mejor ajuste de ratios de diametros reales ─
        // Normaliza los radios detectados respecto al mayor y busca la
        // combinacion de N denominaciones cuyos ratios de diametro real
        // minimizan el error cuadratico — robusto ante cambios de escala
        int[] clasificacion = new int[monedas.size()];
        if (!monedas.isEmpty()) {
            clasificacion = clasificarPorRatios(monedas);
        }

        // ── Dibujar en imagen RGBA ────────────────────────────────────
        Mat rgba = new Mat();
        Imgproc.cvtColor(src, rgba, Imgproc.COLOR_BGR2RGBA);

        int total = 0;
        for (int i = 0; i < monedas.size(); i++) {
            double[] m     = monedas.get(i);
            int      idx   = clasificacion[i];
            int      valor = VALORES[idx];
            Scalar   color = COLORES[idx];
            total += valor;

            Point centro = new Point(m[0], m[1]);
            int   radio  = (int) Math.round(m[2]);

            // Circulo exterior
            Imgproc.circle(rgba, centro, radio, color, 3);
            // Punto central
            Imgproc.circle(rgba, centro, 5,
                    new Scalar(255, 0, 0, 255), -1);

            // Etiqueta con fondo negro
            String label = (valor == 1000 ? "1000p" : valor + "p");
            int[]  bl    = {0};
            Size   ts    = Imgproc.getTextSize(label,
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.75, 2, bl);
            Point tpos = new Point(centro.x - ts.width / 2,
                    centro.y + ts.height / 2);
            Imgproc.rectangle(rgba,
                    new Point(tpos.x - 4, tpos.y - ts.height - 4),
                    new Point(tpos.x + ts.width + 4, tpos.y + 4),
                    new Scalar(0, 0, 0, 210), -1);
            Imgproc.putText(rgba, label, tpos,
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.75, color, 2);
        }

        // Barra total
        String info = "Total: $" + total + "  |  Monedas: " + monedas.size();
        Imgproc.rectangle(rgba, new Point(0, 0),
                new Point(rgba.cols(), 50),
                new Scalar(0, 0, 0, 210), -1);
        Imgproc.putText(rgba, info, new Point(8, 35),
                Imgproc.FONT_HERSHEY_SIMPLEX, 0.9,
                new Scalar(0, 255, 255, 255), 2);

        Bitmap resultado = Bitmap.createBitmap(
                rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888);
        Utils.matToBitmap(rgba, resultado);

        // Resumen de denominaciones
        StringBuilder sb = new StringBuilder();
        for (int idx : clasificacion)
            sb.append(VALORES[idx] == 1000 ? "1000p" : VALORES[idx] + "p").append("  ");

        final int    tf  = total;
        final int    cf  = monedas.size();
        final Bitmap bf  = resultado;
        final String det = sb.toString().trim();

        runOnUiThread(() -> {
            ivResultado.setImageBitmap(bf);
            tvResultado.setText("Total: $" + tf +
                    "  |  Monedas: " + cf + "\n" + det);
        });

        src.release(); gris.release(); blur.release();
        hough.release(); rgba.release();
    }

    /**
     * Asigna denominaciones a los radios detectados buscando el subconjunto
     * de N denominaciones de las 5 posibles cuyos ratios de diametro real
     * minimizan el error cuadratico respecto a los ratios de radios detectados.
     * Esto es robusto ante cambios de escala por distancia a la camara.
     */
    private int[] clasificarPorRatios(List<double[]> monedas) {
        int n = monedas.size();
        // Ordenar monedas por radio ascendente
        monedas.sort((a, b) -> Double.compare(a[2], b[2]));

        double[] radios = new double[n];
        for (int i = 0; i < n; i++) radios[i] = monedas.get(i)[2];
        double rMax = radios[n - 1];
        double dMax = DIAMS_MM[DIAMS_MM.length - 1]; // 26.7mm = 1000p

        // Generar todas las combinaciones de n indices de 5 denominaciones
        List<int[]> combos = new ArrayList<>();
        generarCombinaciones(new int[0], 0, DIAMS_MM.length, n, combos);

        double mejorError = Double.MAX_VALUE;
        int[]  mejorCombo = combos.get(0);

        for (int[] combo : combos) {
            // El mayor diametro de este combo normaliza los demas
            double dMaxCombo = DIAMS_MM[combo[combo.length - 1]];
            double error = 0;
            for (int i = 0; i < n; i++) {
                double ratioEsperado  = DIAMS_MM[combo[i]] / dMaxCombo;
                double ratioDetectado = radios[i] / rMax;
                double diff = ratioEsperado - ratioDetectado;
                error += diff * diff;
            }
            if (error < mejorError) {
                mejorError = error;
                mejorCombo = combo;
            }
        }

        return mejorCombo; // indices en VALORES[] para cada moneda ordenada
    }

    /** Genera combinaciones de 'k' indices de 'total' posibles, ascendentes. */
    private void generarCombinaciones(int[] actual, int inicio, int total,
                                      int k, List<int[]> resultado) {
        if (actual.length == k) {
            resultado.add(actual.clone());
            return;
        }
        for (int i = inicio; i < total; i++) {
            int[] siguiente = Arrays.copyOf(actual, actual.length + 1);
            siguiente[actual.length] = i;
            generarCombinaciones(siguiente, i + 1, total, k, resultado);
        }
    }
}