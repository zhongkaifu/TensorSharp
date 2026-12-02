using System;
using System.IO;
using TensorSharp.Runtime;
using static System.Net.Mime.MediaTypeNames;

namespace TensorSharp.Models.Media
{
	public enum MediaPathType
	{
		Unknown,
		File,
		Base64,
		URL
	}

	public enum MediaType
	{
		Unknown,
		Text,
		Image,
		Audio,
		Video
	}

	public enum MediaFormat
	{
		Unknown,
		// Image Formats
		Png,
		Jpeg,
		Heic,
		Gif,
		Bmp,
		WebP,
		Psd,
		Tiff,
		// Text Formats
		Txt,
		// Audio Formats
		// Video Formats
	}

	public static class MediaFormatExtensions
	{
		public static string ToExtension(this MediaFormat format) => format switch
		{
			MediaFormat.Unknown => string.Empty,
			// Image Formats
			MediaFormat.Png => "png",
			MediaFormat.Jpeg => "jpeg",
			MediaFormat.Heic => "heic",
			MediaFormat.Gif => "gif",
			MediaFormat.Bmp => "bmp",
			MediaFormat.WebP => "webp",
			MediaFormat.Psd => "psd",
			MediaFormat.Tiff => "tiff",
			// Text Formats
			MediaFormat.Txt => "txt"
		};
	}

	
	public class MediaSource
	{
		internal const int MaxBase64HeaderLength = 100;
		internal const int MaxAttachmentBytes = 32 * 1024 * 1024;

		public MediaPathType PathType { get; protected set; }
		public string Path { get; protected set; }

		private string _mediaContentId = null;
		private byte[] _content = null;
		private MediaFormat? _mediaFormat = null;
		private MediaType? _mediaType = null;

		public MediaSource(string path)
		{
			Path = path?.Trim();

			if (string.IsNullOrEmpty(Path)) 
				throw new ArgumentNullException("MediaSource path cannot be empty");

			if (CheckBase64Path(Path))
			{
				PathType = MediaPathType.Base64;
			}
			else if (CheckUrlPath(Path))
			{
				PathType = MediaPathType.URL;
			}
			else if (LooksLikePath(Path))
			{
				PathType = MediaPathType.File;
			}
			else
			{
				throw new ArgumentNullException("MediaSource path is not a valid format");
			}
		}

		public byte[] GetContent()
		{
			switch (PathType)
			{
				case MediaPathType.File:
					_content ??= File.ReadAllBytes(Path);
					break;
				case MediaPathType.Base64:
					_content ??= ConvertContentFromBase64(Path);
					break;
				default:
					throw new Exception($"MediaSource could not get content for input type \"{PathType}\"");
			}

			return _content;
		}

		public long GetContentLength()
		{
			switch (PathType)
			{
				case MediaPathType.File:
					return new FileInfo(Path).Length;
				case MediaPathType.Base64:
					return GetContent().Length;
				default:
					throw new Exception($"MediaSource could not get content length for input type \"{PathType}\"");
			}
		}

		public string GetMediaContentId()
		{
			if (_mediaContentId == null)
			{
				switch (PathType)
				{
					case MediaPathType.File:
						_mediaContentId = MediaContentId.OfFile(Path);
						break;
					case MediaPathType.Base64:
						_content ??= ConvertContentFromBase64(Path);
						_mediaContentId = MediaContentId.OfBytes(_content);
						break;
					default:
						throw new Exception($"MediaSource could not handle file with input type \"{PathType}\"");
				}
			}

			return _mediaContentId;
		}

		public MediaFormat GetMediaFormat()
		{
			_mediaFormat ??= SniffFormat(GetContent());
			return _mediaFormat ?? MediaFormat.Unknown;
		}

		public MediaType GetMediaType()
		{
			if (_mediaType == null)
			{
				switch (GetMediaFormat())
				{
					case MediaFormat.Png:
					case MediaFormat.Jpeg:
					case MediaFormat.Heic:
					case MediaFormat.Gif:
					case MediaFormat.WebP:
					case MediaFormat.Tiff:
					case MediaFormat.Psd:
					case MediaFormat.Bmp:
						_mediaType = MediaType.Image;
						break;
				}
			}

			return _mediaType ?? MediaType.Unknown;
		}

		public static bool CheckBase64Path(ReadOnlySpan<char> path)
		{
			var commaIndex = -1;

			if (path.IsEmpty)
				return false;

			int searchLimit = Math.Min(path.Length, MaxBase64HeaderLength);
			commaIndex = path.Slice(0, searchLimit).IndexOf(',');
			if (commaIndex == -1) return false;

			ReadOnlySpan<char> header = path.Slice(0, commaIndex);

			if (!header.StartsWith("data:", StringComparison.OrdinalIgnoreCase) ||
				!header.EndsWith(";base64", StringComparison.OrdinalIgnoreCase))
				return false;

			return true;
		}

		public static byte[] ConvertContentFromBase64(ReadOnlySpan<char> path)
		{
			int searchLimit = Math.Min(path.Length, MaxBase64HeaderLength);
			int commaIndex = path.Slice(0, searchLimit).IndexOf(',');
			var base64Payload = path.Slice(commaIndex + 1).Trim();

			if (base64Payload.IsEmpty) return Array.Empty<byte>();

			int maxByteCount = base64Payload.Length * 3 / 4;

			if(maxByteCount > MaxAttachmentBytes)
				throw new ArgumentException($"Base64 content length exceeds {MaxAttachmentBytes} bytes");

			byte[] result = new byte[maxByteCount];

			if (Convert.TryFromBase64Chars(base64Payload, result, out int bytesWritten))
			{
				if (bytesWritten < result.Length)
				{
					Array.Resize(ref result, bytesWritten);
				}
				return result;
			}

			throw new ArgumentException("Invalid or malformed base64 content present");
		}

		public static bool CheckUrlPath(ReadOnlySpan<char> path)
		{
			if (path.IsEmpty)
			{
				return false;
			}

			int searchLimit = Math.Min(path.Length, MaxBase64HeaderLength);
			var urlSeparator = path.Slice(0, searchLimit).IndexOf("://");
			if (urlSeparator == -1)
			{
				return false;
			}

			return true;
		}

		public static bool LooksLikePath(string text)
		=> !text.StartsWith("data:", StringComparison.OrdinalIgnoreCase) &&
		   text.Length <= 4096 && text.IndexOfAny([' ', '	', '\n']) < 0 &&
		   (text.Contains('/', StringComparison.Ordinal) || text.Contains('\\', StringComparison.Ordinal)) &&
		   text.Contains('.', StringComparison.Ordinal);

		/// <summary>
		/// The container formats the image processors decode, told apart by their leading bytes.
		/// <c>TensorSharp.Models.Media.ImageFormatSniffer</c> is the authority that actually
		/// dispatches decoding; this check only fails a non-image fast, with a 422 naming the
		/// reason, instead of letting it reach the vision tower as a decode failure.
		/// </summary>
		internal static MediaFormat SniffFormat(ReadOnlySpan<byte> d)
		{
			// Image File Formats
			if (d.Length >= 8 && d[0] == 0x89 && d[1] == 0x50 && d[2] == 0x4E && d[3] == 0x47 &&
				d[4] == 0x0D && d[5] == 0x0A && d[6] == 0x1A && d[7] == 0x0A) return MediaFormat.Png;
			if (d.Length >= 2 && d[0] == 0xFF && d[1] == 0xD8) return MediaFormat.Jpeg;
			if (IsHeif(d)) return MediaFormat.Heic;
			if (d.Length >= 6 && d[0] == (byte)'G' && d[1] == (byte)'I' && d[2] == (byte)'F' &&
				d[3] == (byte)'8' && (d[4] == (byte)'7' || d[4] == (byte)'9') && d[5] == (byte)'a') return MediaFormat.Gif;
			if (d.Length >= 12 && d[0] == (byte)'R' && d[1] == (byte)'I' && d[2] == (byte)'F' && d[3] == (byte)'F' &&
				d[8] == (byte)'W' && d[9] == (byte)'E' && d[10] == (byte)'B' && d[11] == (byte)'P') return MediaFormat.WebP;
			if (d.Length >= 4 && ((d[0] == (byte)'I' && d[1] == (byte)'I' && d[2] == 0x2A && d[3] == 0x00) ||
								  (d[0] == (byte)'M' && d[1] == (byte)'M' && d[2] == 0x00 && d[3] == 0x2A))) return MediaFormat.Tiff;
			// "BM" is a weak two-byte magic, so every stronger signature gets first refusal.
			if (d.Length >= 14 && d[0] == (byte)'B' && d[1] == (byte)'M') return MediaFormat.Bmp;

			return MediaFormat.Unknown;
		}

		internal static bool IsHeif(ReadOnlySpan<byte> d)
		{
			if (d.Length < 12 || d[4] != (byte)'f' || d[5] != (byte)'t' || d[6] != (byte)'y' || d[7] != (byte)'p')
				return false;
			int boxSize = (d[0] << 24) | (d[1] << 16) | (d[2] << 8) | d[3];
			if (boxSize <= 0 || boxSize > d.Length) boxSize = d.Length;
			if (IsHeifBrand(d, 8)) return true;
			for (int offset = 16; offset + 4 <= boxSize; offset += 4)
				if (IsHeifBrand(d, offset)) return true;
			return false;
		}

		internal static bool IsHeifBrand(ReadOnlySpan<byte> d, int offset)
		{
			if (offset < 0 || offset + 4 > d.Length) return false;
			return System.Text.Encoding.ASCII.GetString(d.Slice(offset, 4)) switch
			{
				"heic" or "heix" or "heim" or "heis" or
				"hevc" or "hevx" or "hevm" or "hevs" or
				"mif1" or "msf1" or "heif" => true,
				_ => false,
			};
		}
	}
}