package com.neuralupscaler.app

/**
 * Decides between one rescaled frame and native-resolution tiles for a full-frame model.
 * Tiles exist to keep the source's own resolution. When one tile's output is already at least as large as the source,
 * rescaling the frame to the model input and running once gives the same or more pixels for a fraction of the NPU time
 * (a 1280x720 2x model on a 1080p video: 1 call and 2560x1440 out, instead of 4 calls and 3840x2160 out).
 */
object TilePolicy
{
	@JvmStatic
	fun singleTileEnough(w: Int, h: Int, tileW: Int, tileH: Int, scale: Int): Boolean =
		tileW * scale >= w && tileH * scale >= h
}
