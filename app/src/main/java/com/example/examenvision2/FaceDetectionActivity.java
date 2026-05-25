package com.example.examenvision2;

import android.Manifest;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.ImageFormat;
import android.graphics.Matrix;
import android.hardware.Camera;
import android.os.Bundle;
import android.util.Log;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.widget.ImageView;
import android.widget.TextView;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import org.opencv.android.OpenCVLoader;
import org.opencv.android.Utils;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.core.MatOfRect;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;

@SuppressWarnings("deprecation")
public class FaceDetectionActivity extends AppCompatActivity
        implements SurfaceHolder.Callback, Camera.PreviewCallback {

    private static final String TAG = "FaceDetection";
    private static final int PERM_CAMARA = 100;

    private SurfaceView surfaceView;
    private SurfaceHolder surfaceHolder;
    private ImageView ivPreview;
    private TextView tvStatus;

    private Camera camera;
    private CascadeClassifier clasificador;
    private Mat gris;
    private boolean procesando = false;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setContentView(R.layout.activity_face_detection);

        tvStatus  = findViewById(R.id.tvStatus);
        ivPreview = findViewById(R.id.ivPreview);
        surfaceView = findViewById(R.id.surfaceView);

        OpenCVLoader.initDebug();
        cargarClasificador();

        surfaceHolder = surfaceView.getHolder();
        surfaceHolder.addCallback(this);

        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.CAMERA}, PERM_CAMARA);
        }
    }

    private void cargarClasificador() {
        try {
            InputStream is = getResources().openRawResource(R.raw.haarcascade_frontalface_default);
            File dir  = getDir("cascade", MODE_PRIVATE);
            File arch = new File(dir, "haarcascade_frontalface_default.xml");
            FileOutputStream fos = new FileOutputStream(arch);
            byte[] buf = new byte[4096];
            int n;
            while ((n = is.read(buf)) != -1) fos.write(buf, 0, n);
            is.close(); fos.close();
            clasificador = new CascadeClassifier(arch.getAbsolutePath());
            if (clasificador.empty()) clasificador = null;
            Log.i(TAG, clasificador != null ? "Cascade OK" : "Cascade VACIO");
        } catch (IOException e) {
            Log.e(TAG, "Error cascade: " + e.getMessage());
        }
    }

    @SuppressWarnings("deprecation")
    private void abrirCamara() {
        try {
            gris = new Mat();
            // Buscar camara frontal
            int idFrontal = -1;
            Camera.CameraInfo info = new Camera.CameraInfo();
            for (int i = 0; i < Camera.getNumberOfCameras(); i++) {
                Camera.getCameraInfo(i, info);
                if (info.facing == Camera.CameraInfo.CAMERA_FACING_FRONT) {
                    idFrontal = i;
                    break;
                }
            }
            camera = (idFrontal >= 0) ? Camera.open(idFrontal) : Camera.open();

            Camera.Parameters params = camera.getParameters();
            // Buscar preview mas pequeño para no saturar
            params.setPreviewFormat(ImageFormat.NV21);
            camera.setParameters(params);
            camera.setPreviewDisplay(surfaceHolder);
            camera.setPreviewCallback(this);

            // Rotar para que se vea vertical
            camera.setDisplayOrientation(90);
            camera.startPreview();

            tvStatus.setText("Camara lista — buscando rostros...");
            Log.i(TAG, "Camara abierta OK");
        } catch (Exception e) {
            Log.e(TAG, "Error abriendo camara: " + e.getMessage());
            tvStatus.setText("Error: " + e.getMessage());
        }
    }

    @Override
    public void onPreviewFrame(byte[] data, Camera cam) {
        if (procesando || clasificador == null) return;
        if (gris == null) gris = new Mat();
        procesando = true;

        Camera.Size size = cam.getParameters().getPreviewSize();
        int w = size.width;
        int h = size.height;

        // Convertir NV21 a Mat gris
        Mat yuv = new Mat(h + h / 2, w, org.opencv.core.CvType.CV_8UC1);
        yuv.put(0, 0, data);
        Imgproc.cvtColor(yuv, gris, Imgproc.COLOR_YUV2GRAY_NV21);
        yuv.release();

        // Rotar 90 grados para que coincida con la orientacion
        Mat grisRot = new Mat();
        org.opencv.core.Core.rotate(gris, grisRot, org.opencv.core.Core.ROTATE_90_COUNTERCLOCKWISE);
        org.opencv.core.Core.flip(grisRot, grisRot, 1);

        // Detectar rostros
        MatOfRect rostros = new MatOfRect();
        clasificador.detectMultiScale(grisRot, rostros, 1.1, 3, 0,
                new Size(60, 60), new Size());

        // Convertir frame a Bitmap para mostrar con rectangulos
        Imgproc.equalizeHist(grisRot, grisRot);
        Mat rgba = new Mat();
        Imgproc.cvtColor(grisRot, rgba, Imgproc.COLOR_GRAY2RGBA);

        Rect[] lista = rostros.toArray();
        for (Rect r : lista) {
            Imgproc.rectangle(rgba, r.tl(), r.br(),
                    new Scalar(0, 255, 0, 255), 4);
            Imgproc.putText(rgba, "Rostro",
                    new Point(r.x, r.y - 8),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.8,
                    new Scalar(0, 255, 0, 255), 2);
        }

        Bitmap bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888);
        Utils.matToBitmap(rgba, bmp);
        grisRot.release();
        rgba.release();

        final int total = lista.length;
        final Bitmap bmpFinal = bmp;
        runOnUiThread(() -> {
            ivPreview.setImageBitmap(bmpFinal);
            tvStatus.setText(total == 0
                    ? "No se detecto ningun rostro"
                    : "Rostros detectados: " + total);
        });

        procesando = false;
    }

    // SurfaceHolder callbacks
    @Override
    public void surfaceCreated(@NonNull SurfaceHolder holder) {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA)
                == PackageManager.PERMISSION_GRANTED) {
            abrirCamara();
        }
    }

    @Override public void surfaceChanged(@NonNull SurfaceHolder h, int f, int w, int g) {}

    @Override
    public void surfaceDestroyed(@NonNull SurfaceHolder holder) {
        cerrarCamara();
    }

    private void cerrarCamara() {
        if (camera != null) {
            camera.setPreviewCallback(null);
            camera.stopPreview();
            camera.release();
            camera = null;
        }
    }

    @Override
    protected void onPause()  { super.onPause();  cerrarCamara(); }
    @Override
    protected void onDestroy(){ super.onDestroy(); cerrarCamara(); }

    @Override
    public void onRequestPermissionsResult(int req,
                                           @NonNull String[] perms, @NonNull int[] results) {
        super.onRequestPermissionsResult(req, perms, results);
        if (req == PERM_CAMARA && results.length > 0
                && results[0] == PackageManager.PERMISSION_GRANTED) {
            // El surface ya existe, abrir camara directamente
            if (surfaceHolder != null) abrirCamara();
        }
    }
}