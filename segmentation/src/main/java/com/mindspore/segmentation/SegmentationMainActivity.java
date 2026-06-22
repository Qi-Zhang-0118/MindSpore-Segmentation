/**
 * Copyright 2020 Huawei Technologies Co., Ltd
 * <p>
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * <p>
 * http://www.apache.org/licenses/LICENSE-2.0
 * <p>
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.mindspore.segmentation;

import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.os.Environment;
import android.provider.MediaStore;
import android.util.Log;
import android.util.Pair;
import android.view.Menu;
import android.view.MenuItem;
import android.view.View;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.Nullable;
import androidx.appcompat.app.AppCompatActivity;
import androidx.appcompat.widget.Toolbar;
import androidx.core.content.FileProvider;

import com.alibaba.android.arouter.facade.annotation.Route;
import com.bumptech.glide.Glide;
import com.mindspore.common.config.MSLinkUtils;
import com.mindspore.common.utils.Utils;
import com.mindspore.customview.dialog.NoticeDialog;

import java.io.File;
import java.io.FileNotFoundException;

/**
 * Main Activity for semantic segmentation functionality.
 */
@Route(path = "/segmentation/SegmentationMainActivity")
public class SegmentationMainActivity extends AppCompatActivity {

    private static final String TAG = "SegmentationMainActivity";

    private static final int RC_CHOOSE_PHOTO = 1;
    private static final int RC_CHOOSE_CAMERA = 2;

    /** FileProvider authority for this module */
    private static final String FILE_PROVIDER_AUTHORITY = "com.mindspore.segmentation.fileprovider";

    private SegmentationModelExecutor modelExecutor;
    private boolean isRunningModel = false;

    private ImageView imgOrigin;
    private ImageView imgResult;
    private TextView tvImage;
    private TextView tvResultInfo;
    private ProgressBar progressBar;

    private Uri imageUri;
    private Bitmap originBitmap;
    private Bitmap maskBitmap;
    private boolean isOverlayMode = false;

    private NoticeDialog noticeDialog;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_segmentation_main);

        init();
    }

    private void init() {
        imgOrigin = findViewById(R.id.img_origin);
        imgResult = findViewById(R.id.img_result);
        tvImage = findViewById(R.id.tv_image);
        tvResultInfo = findViewById(R.id.tv_result_info);
        progressBar = findViewById(R.id.progress);

        Toolbar toolbar = findViewById(R.id.segmentation_toolbar);
        setSupportActionBar(toolbar);
        toolbar.setNavigationOnClickListener(view -> finish());

        modelExecutor = new SegmentationModelExecutor(this);
    }

    @Override
    public boolean onCreateOptionsMenu(Menu menu) {
        getMenuInflater().inflate(R.menu.menu_setting_app, menu);
        return true;
    }

    @Override
    public boolean onOptionsItemSelected(MenuItem item) {
        int itemId = item.getItemId();
        if (itemId == R.id.item_help) {
            showHelpDialog();
        } else if (itemId == R.id.item_more) {
            Utils.openBrowser(this, MSLinkUtils.HELP_STYLE_TRANSFER);
        }
        return super.onOptionsItemSelected(item);
    }

    private void showHelpDialog() {
        noticeDialog = new NoticeDialog(this);
        noticeDialog.setTitleString(getString(R.string.explain_title));
        noticeDialog.setContentString(getString(R.string.explain_segmentation));
        noticeDialog.setYesOnclickListener(() -> noticeDialog.dismiss());
        noticeDialog.show();
    }

    /**
     * Click handler for photo selection button.
     */
    public void onClickPhoto(View view) {
        openGallery(RC_CHOOSE_PHOTO);
        tvImage.setVisibility(View.GONE);
    }

    /**
     * Click handler for camera button.
     */
    public void onClickCamera(View view) {
        openCamera();
        tvImage.setVisibility(View.GONE);
    }

    /**
     * Click handler for execute button.
     */
    public void onClickExecute(View view) {
        if (originBitmap == null) {
            Toast.makeText(this, R.string.toast_original, Toast.LENGTH_SHORT).show();
            return;
        }

        if (!isRunningModel) {
            isRunningModel = true;
            progressBar.setVisibility(View.VISIBLE);
            tvResultInfo.setVisibility(View.GONE);

            // Run segmentation in background thread
            new Thread(() -> {
                SegmentationResult result = modelExecutor.execute(originBitmap);

                runOnUiThread(() -> {
                    progressBar.setVisibility(View.INVISIBLE);
                    isRunningModel = false;

                    if (result != null && result.getMaskBitmap() != null) {
                        maskBitmap = result.getMaskBitmap();
                        isOverlayMode = false;

                        // Show result
                        Glide.with(this).load(maskBitmap).into(imgResult);

                        // Show result info
                        String info = "推理耗时: " + result.getInferenceTime() + " ms\n" +
                                "检测类别: " + result.getDetectedClassesString();
                        tvResultInfo.setText(info);
                        tvResultInfo.setVisibility(View.VISIBLE);

                        Toast.makeText(this, "分割完成", Toast.LENGTH_SHORT).show();
                    } else {
                        Toast.makeText(this, R.string.toast_execute_fail, Toast.LENGTH_SHORT).show();
                    }
                });
            }).start();
        } else {
            Toast.makeText(this, R.string.toast_model_run, Toast.LENGTH_SHORT).show();
        }
    }

    /**
     * Click handler for overlay button.
     */
    public void onClickOverlay(View view) {
        if (originBitmap == null || maskBitmap == null) {
            Toast.makeText(this, "请先执行分割", Toast.LENGTH_SHORT).show();
            return;
        }

        if (isOverlayMode) {
            // Switch back to mask view
            Glide.with(this).load(maskBitmap).into(imgResult);
            isOverlayMode = false;
        } else {
            // Create overlay
            Bitmap overlay = SegmentationModelExecutor.createOverlay(originBitmap, maskBitmap, 0.5f);
            Glide.with(this).load(overlay).into(imgResult);
            isOverlayMode = true;
        }
    }

    private void openGallery(int requestCode) {
        Intent intent = new Intent(Intent.ACTION_PICK, null);
        intent.setDataAndType(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, "image/*");
        startActivityForResult(intent, requestCode);
    }

    private void openCamera() {
        Intent intent = new Intent(MediaStore.ACTION_IMAGE_CAPTURE);
        if (intent.resolveActivity(getPackageManager()) != null) {
            String tempPhotoPath = Environment.getExternalStorageDirectory() + File.separator + "photo_segmentation.jpeg";
            File photoFile = new File(tempPhotoPath);
            imageUri = FileProvider.getUriForFile(this, FILE_PROVIDER_AUTHORITY, photoFile);
            intent.putExtra(MediaStore.EXTRA_OUTPUT, imageUri);
            intent.addFlags(Intent.FLAG_GRANT_WRITE_URI_PERMISSION | Intent.FLAG_GRANT_READ_URI_PERMISSION);
            startActivityForResult(intent, RC_CHOOSE_CAMERA);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, @Nullable Intent data) {
        super.onActivityResult(requestCode, resultCode, data);

        if (resultCode == RESULT_OK) {
            if (requestCode == RC_CHOOSE_PHOTO) {
                if (data != null && data.getData() != null) {
                    imageUri = data.getData();
                    showOriginImage();
                }
            } else if (requestCode == RC_CHOOSE_CAMERA) {
                showOriginCamera();
            }
        }
    }

    private void showOriginImage() {
        Pair<Integer, Integer> targetSize = getTargetSize();
        originBitmap = BitmapUtils.loadFromPath(this, imageUri, targetSize.first, targetSize.second);

        if (originBitmap != null) {
            Glide.with(this).load(originBitmap).into(imgOrigin);
            imgResult.setImageDrawable(null);
            tvResultInfo.setVisibility(View.GONE);
        } else {
            Toast.makeText(this, "图片加载失败", Toast.LENGTH_SHORT).show();
        }
    }

    private void showOriginCamera() {
        Log.d(TAG, "showOriginCamera called, imageUri: " + imageUri);

        if (imageUri == null) {
            Log.e(TAG, "imageUri is null!");
            Toast.makeText(this, "相机图片URI为空", Toast.LENGTH_SHORT).show();
            return;
        }

        try {
            Bitmap bitmap = BitmapFactory.decodeStream(getContentResolver().openInputStream(imageUri));
            Log.d(TAG, "BitmapFactory.decodeStream result: " + (bitmap != null ? bitmap.getWidth() + "x" + bitmap.getHeight() : "null"));

            if (bitmap != null) {
                Pair<Integer, Integer> targetSize = getTargetSize();
                originBitmap = BitmapUtils.zoomImage(bitmap, targetSize.first, targetSize.second);
                Log.d(TAG, "zoomImage result: " + (originBitmap != null ? originBitmap.getWidth() + "x" + originBitmap.getHeight() : "null"));

                if (originBitmap != null) {
                    Glide.with(this).load(originBitmap).into(imgOrigin);
                    imgResult.setImageDrawable(null);
                    tvResultInfo.setVisibility(View.GONE);
                    Toast.makeText(this, "图片加载成功", Toast.LENGTH_SHORT).show();
                } else {
                    Toast.makeText(this, "图片处理失败", Toast.LENGTH_SHORT).show();
                }
            } else {
                Log.e(TAG, "BitmapFactory.decodeStream returned null, URI: " + imageUri);
                Toast.makeText(this, "相机图片解码失败", Toast.LENGTH_SHORT).show();
            }
        } catch (FileNotFoundException e) {
            Log.e(TAG, "FileNotFoundException: " + e.getMessage());
            Toast.makeText(this, "相机图片未找到: " + e.getMessage(), Toast.LENGTH_LONG).show();
        } catch (Exception e) {
            Log.e(TAG, "Exception: " + e.getMessage(), e);
            Toast.makeText(this, "图片加载出错: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private Pair<Integer, Integer> getTargetSize() {
        int maxWidth = imgOrigin.getWidth();
        int maxHeight = imgOrigin.getHeight();

        if (maxWidth <= 0) maxWidth = 512;
        if (maxHeight <= 0) maxHeight = 512;

        return new Pair<>(maxWidth, maxHeight);
    }
}