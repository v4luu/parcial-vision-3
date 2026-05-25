package com.example.examenvision2;

import android.content.Intent;
import android.os.Bundle;
import android.widget.Button;
import androidx.appcompat.app.AppCompatActivity;

public class MainActivity extends AppCompatActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        Button btnFace = findViewById(R.id.btnFaceDetection);
        Button btnCoin = findViewById(R.id.btnCoinDetection);

        btnFace.setOnClickListener(v ->
                startActivity(new Intent(this, FaceDetectionActivity.class)));

        btnCoin.setOnClickListener(v ->
                startActivity(new Intent(this, CoinDetectionActivity.class)));
    }
}