import { Link } from 'react-router';

export default function NotFound() {
  return (
    <div className="grid min-h-full place-items-center px-6 text-center">
      <div>
        <p className="text-sm font-semibold text-brand-600">404</p>
        <h1 className="mt-2 text-2xl font-semibold">Page not found</h1>
        <Link to="/" className="mt-6 inline-block text-sm font-medium text-brand-600">
          Back to home
        </Link>
      </div>
    </div>
  );
}
