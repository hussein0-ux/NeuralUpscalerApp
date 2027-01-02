package com.neuralupscaler.app;

import androidx.annotation.OptIn;
import androidx.media3.common.audio.AudioProcessor;
import androidx.media3.common.audio.BaseAudioProcessor;
import androidx.media3.common.util.UnstableApi;

import java.nio.ByteBuffer;

/**
 * Delays the sound so it lines up with a picture that the generated-frame and neural steps hold back by a frame or two.
 * Works on any PCM encoding: it only moves bytes, in whole audio frames.
 */
@OptIn(markerClass = UnstableApi.class)
final class AudioDelay extends BaseAudioProcessor {
    private volatile int wantedMs;
    private int appliedMs = -1;
    private final DelayLine line = new DelayLine();

    void setDelayMs(int ms) { wantedMs = Math.max(0, ms); }

    @Override
    protected AudioProcessor.AudioFormat onConfigure(AudioProcessor.AudioFormat inputAudioFormat)
            throws UnhandledAudioFormatException {
        if (inputAudioFormat.bytesPerFrame <= 0 || inputAudioFormat.sampleRate <= 0) {
            throw new UnhandledAudioFormatException(inputAudioFormat);
        }
        return inputAudioFormat;       // same format out as in
    }

    private void applyDelay() {
        final int ms = wantedMs;
        if (ms == appliedMs) return;
        appliedMs = ms;
        final long frames = (long) ms * inputAudioFormat.sampleRate / 1000L;
        line.setSize((int) (frames * inputAudioFormat.bytesPerFrame));
    }

    @Override
    public void queueInput(ByteBuffer inputBuffer) {
        final int n = inputBuffer.remaining();
        if (n == 0) return;
        applyDelay();
        final byte[] in = new byte[n];
        inputBuffer.get(in);
        final byte[] out = new byte[n];
        line.process(in, 0, out, 0, n);
        replaceOutputBuffer(n).put(out).flip();
    }

    @Override
    protected void onQueueEndOfStream() {
        final byte[] tail = line.drain();
        appliedMs = -1;
        if (tail.length > 0) replaceOutputBuffer(tail.length).put(tail).flip();
    }

    @Override
    protected void onFlush() {
        line.setSize(0);
        appliedMs = -1;
    }

    @Override
    protected void onReset() {
        line.setSize(0);
        appliedMs = -1;
    }
}
